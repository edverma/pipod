/**
 * src/core/providers/floo.ts — Floo sandboxes as a pod backend.
 *
 * Floo (https://getfloo.com) runs isolated sandboxes whose files live in a
 * workspace: a micro-VM attaches when a command runs and lets go once the
 * sandbox goes idle, and the sandbox keeps its files, env and id between
 * machines. That maps onto this contract as a *persistent* sandbox: `stop()`
 * pauses it, `start()` resumes it, and the workdir survives in between.
 *
 * The wire spoken here is the one the published `floo-sandbox` Python SDK
 * speaks (read from the 0.2.0 wheel): one POST per call to
 * `{apiUrl}/v1/sandbox/<call>`, a JSON line followed by raw payload bytes,
 * `Authorization: Bearer <key>` and a `Floo-Sandbox-Wire: 1` header. There is
 * no TypeScript SDK, so this adapter is that client, sized to the calls the
 * provider contract needs. It has not been run against a live Floo key yet;
 * the capability gaps below are declared, not papered over:
 *
 * - A persistent Floo sandbox lives at most 24 hours from creation, then it
 *   is terminated. Pods here are therefore day-scale, not the
 *   stop/archive/attach-next-week lifecycle the native sandbox offers.
 * - No server-side archive, no last-activity report, no PTY reattach, and
 *   `list`/`wait` cannot tell a paused sandbox from a running one, so
 *   `state()` trusts this handle's own pause/resume record.
 * - Images are built by Floo from `FROM <ref>`: the ref must be pullable by
 *   Floo (a public registry image, or one the operator has made reachable).
 *   The private pi-pod-base mirror cannot be pulled this way, and there is
 *   no image-build/mirror surface to prepare it through.
 * - Disk size follows the machine size Floo picks from cpu/memory
 *   (4/8/16 GiB); `resources.diskGB` cannot be set.
 * - The Floo key is a full account key, so unlike the native provider's
 *   derived activity token it is never injected into the pod: no
 *   `credentialEnvNames`, no keepalive script, and `FLOO_KEY` is stripped
 *   from every env map that leaves for Floo.
 */
import { readFile } from "node:fs/promises";
import { PiPodError } from "../errors.js";
import { PROVIDER_META } from "./meta.js";
import { describeError, rejectConfigApiKey } from "./util.js";
import type {
  ExecOpts,
  ExecResult,
  ImageInfo,
  ProviderCapabilities,
  PtyOpenOpts,
  PtySession,
  Sandbox,
  SandboxInfo,
  SandboxProvider,
  SandboxSpec,
  SandboxState,
} from "./types.js";

export const FLOO_CAPABILITIES: ProviderCapabilities = {
  serverSideArchive: false,
  // A persistent sandbox is terminated 24h after creation; nothing archives
  // beyond that, so the honest archive window is one day at most.
  archiveMaxDays: 1,
  archiveTransition: { kind: "same-as-stop", expiryDays: null },
  framedSessionReconnect: false,
  reportsLastActivity: false,
  ptyReattach: false,
  secretEnv: false,
  environmentPersistence: "persistent",
  idleAutoStop: "configurable",
  idleAutoStopMaxMinutes: 24 * 60,
  resourceSizing: "per-sandbox",
  unsupportedResourceSizing: ["diskGB"],
  egressEnforcement: "domain",
  egressAddressFamily: "dual",
  egressMaxEntries: 100,
  workdirSurvivesStop: true,
};

const DEFAULT_API_URL = "https://api.getfloo.com";
const WIRE_VERSION = "1";
/** Persistent sandboxes live a day at most (the SDK's PERSISTENT_SECONDS). */
const PERSISTENT_SECONDS = 24 * 3600;
/** Largest Floo machine size: 4 vCPUs, 4096 MiB (the SDK's size table). */
const MAX_CPU = 4;
const MAX_MEMORY_MIB = 4096;
/** Floo tag limits (the SDK's wire checks): 32 tags, 64-char keys, 256-char values. */
const MAX_TAGS = 32;
const MAX_TAG_KEY = 64;
const MAX_TAG_VALUE = 256;
/** How long one `output`/`image` call waits server-side before answering. */
const WAIT_SECONDS = 20;
/** Bound on waiting for a first-time image build, which takes minutes. */
const IMAGE_BUILD_TIMEOUT_MS = 30 * 60_000;

interface FlooProviderConfig {
  apiUrl: string;
  app: string;
  orgId?: string;
}

function readProviderConfig(raw: Record<string, unknown>): FlooProviderConfig {
  rejectConfigApiKey(raw, "floo", PROVIDER_META.floo.credentialEnv);
  const apiUrlRaw = raw["apiUrl"] ?? process.env["FLOO_API_URL"] ?? DEFAULT_API_URL;
  if (typeof apiUrlRaw !== "string") {
    throw new PiPodError("providers.floo.apiUrl must be a string");
  }
  let apiUrl: URL;
  try {
    apiUrl = new URL(apiUrlRaw);
  } catch (error) {
    throw new PiPodError(`providers.floo.apiUrl: expected an absolute URL`, { cause: error });
  }
  const loopback = ["127.0.0.1", "::1", "localhost"].includes(apiUrl.hostname);
  if (apiUrl.protocol !== "https:" && !(apiUrl.protocol === "http:" && loopback)) {
    throw new PiPodError("providers.floo.apiUrl must be https (http only on loopback)");
  }
  if (apiUrl.username || apiUrl.password) {
    throw new PiPodError("providers.floo.apiUrl must not contain credentials", {
      hint: `set ${PROVIDER_META.floo.credentialEnv}=<key> separately`,
    });
  }
  const app = raw["app"] ?? "pi-pod";
  if (typeof app !== "string" || app.trim() === "") {
    throw new PiPodError("providers.floo.app must be a non-empty string");
  }
  const orgId = raw["orgId"] ?? process.env["FLOO_ORG_ID"];
  if (orgId !== undefined && typeof orgId !== "string") {
    throw new PiPodError("providers.floo.orgId must be a string");
  }
  return {
    apiUrl: apiUrlRaw.replace(/\/+$/, ""),
    app,
    ...(orgId ? { orgId } : {}),
  };
}

/** One wire answer: the JSON fields line, plus the raw payload after it. */
interface WireAnswer {
  fields: Record<string, unknown>;
  payload: Uint8Array;
}

class FlooWireError extends Error {
  constructor(
    message: string,
    readonly raised: string,
    readonly status?: number,
  ) {
    super(message);
    this.name = "FlooWireError";
  }

  get notFound(): boolean {
    return this.raised === "NotFoundError" || this.status === 404;
  }
}

class FlooClient {
  constructor(
    private readonly config: FlooProviderConfig,
    private readonly apiKey: string,
  ) {}

  async call(
    name: string,
    args: Record<string, unknown> = {},
    payload: Uint8Array = new Uint8Array(),
  ): Promise<WireAnswer> {
    const head = new TextEncoder().encode(`${JSON.stringify(args)}\n`);
    const body = new Uint8Array(head.length + payload.length);
    body.set(head);
    body.set(payload, head.length);
    let response: Response;
    try {
      response = await fetch(`${this.config.apiUrl}/v1/sandbox/${name}`, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${this.apiKey}`,
          "Content-Type": "application/octet-stream",
          "User-Agent": "pi-pod",
          "Floo-Sandbox-Wire": WIRE_VERSION,
          ...(this.config.orgId ? { "X-Floo-Org-Id": this.config.orgId } : {}),
        },
        body,
      });
    } catch (error) {
      throw new PiPodError(`reaching Floo failed: ${describeError(error)}`, {
        transient: true,
        cause: error,
      });
    }
    const bytes = new Uint8Array(await response.arrayBuffer());
    if (!response.ok) {
      const said = new TextDecoder().decode(bytes.slice(0, 300)).trim();
      throw new FlooWireError(
        `Floo answered ${response.status}${said ? `: ${said}` : ""}`,
        response.status === 401 || response.status === 403 ? "AuthError" : "Error",
        response.status,
      );
    }
    const newline = bytes.indexOf(0x0a);
    if (newline < 0) {
      throw new PiPodError("Floo's answer made no sense: no fields line");
    }
    let fields: unknown;
    try {
      fields = JSON.parse(new TextDecoder().decode(bytes.slice(0, newline)));
    } catch (error) {
      throw new PiPodError("Floo's answer made no sense: fields are not JSON", { cause: error });
    }
    if (fields === null || typeof fields !== "object" || Array.isArray(fields)) {
      throw new PiPodError("Floo's answer made no sense: fields are not an object");
    }
    const record = fields as Record<string, unknown>;
    const error = record["error"];
    if (error !== undefined) {
      const raised =
        error !== null && typeof error === "object" && typeof (error as { raised?: unknown }).raised === "string"
          ? (error as { raised: string }).raised
          : "Error";
      const message =
        error !== null && typeof error === "object" && typeof (error as { message?: unknown }).message === "string"
          ? (error as { message: string }).message
          : "Floo refused the call";
      throw new FlooWireError(message, raised);
    }
    return { fields: record, payload: bytes.slice(newline + 1) };
  }
}

function mapError(error: unknown, what: string): never {
  if (error instanceof FlooWireError) {
    const authHint =
      error.raised === "AuthError" || error.status === 401 || error.status === 403
        ? `check ${PROVIDER_META.floo.credentialEnv} (see ${PROVIDER_META.floo.dashboardUrl}); ` +
          "a person's key also needs providers.floo.orgId (or FLOO_ORG_ID) naming the org"
        : undefined;
    throw new PiPodError(`${what} failed: ${error.message}`, {
      ...(authHint ? { hint: authHint } : {}),
      ...(error.status === undefined ? {} : { status: error.status }),
      cause: error,
    });
  }
  if (error instanceof PiPodError) throw error;
  throw new PiPodError(`${what} failed: ${describeError(error)}`, { cause: error });
}

/** The pod never sees the account key: strip it from any env headed to Floo. */
function scopeEnv(env: Record<string, string>): Record<string, string> {
  const credentialEnv = PROVIDER_META.floo.credentialEnv;
  if (env[credentialEnv] === undefined) return env;
  return Object.fromEntries(Object.entries(env).filter(([name]) => name !== credentialEnv));
}

/** Labels become Floo tags, within Floo's tag limits. */
function tagsOf(labels: Record<string, string>): Record<string, string> {
  const entries = Object.entries(labels)
    .filter(([key]) => key.length > 0 && key.length <= MAX_TAG_KEY)
    .slice(0, MAX_TAGS)
    .map(([key, value]) => [key, value.slice(0, MAX_TAG_VALUE)] as const);
  return Object.fromEntries(entries);
}

function networkOf(spec: SandboxSpec): Record<string, unknown> | undefined {
  if (spec.egress.mode === "open") return undefined;
  const cidrs: string[] = [];
  const domains: string[] = [];
  for (const host of spec.egress.hosts) {
    if (host.includes("/")) cidrs.push(host);
    else domains.push(host.toLowerCase());
  }
  if (cidrs.length > 100 || domains.length > 100) {
    throw new PiPodError(
      `Floo egress allowlists hold at most 100 CIDRs and 100 domains, got ${cidrs.length} and ${domains.length}`,
    );
  }
  if (cidrs.length === 0 && domains.length === 0) return { blocked: true };
  return { cidrs, domains };
}

function sizeOf(spec: SandboxSpec): Record<string, unknown> {
  const cpu = spec.resources?.cpu;
  const memoryGB = spec.resources?.memoryGB;
  if (cpu === undefined && memoryGB === undefined) return {};
  const memoryMiB = memoryGB === undefined ? undefined : Math.round(memoryGB * 1024);
  if ((cpu !== undefined && cpu > MAX_CPU) || (memoryMiB !== undefined && memoryMiB > MAX_MEMORY_MIB)) {
    throw new PiPodError(
      `Floo sandboxes top out at ${MAX_CPU} vCPUs and ${MAX_MEMORY_MIB / 1024} GiB of memory, ` +
        `got cpu=${cpu ?? "-"} memoryGB=${memoryGB ?? "-"}`,
      { hint: "lower resources.cpu / resources.memoryGB for pods on this provider" },
    );
  }
  return {
    ...(cpu === undefined ? {} : { cpu: [cpu, cpu] }),
    ...(memoryMiB === undefined ? {} : { memory: [memoryMiB, memoryMiB] }),
  };
}

/** An image ref Floo can be handed as a Dockerfile `FROM` line, nothing else. */
function dockerfileOf(ref: string, workdir: string): string {
  if (!/^[A-Za-z0-9][A-Za-z0-9._\-/:@]*$/.test(ref)) {
    throw new PiPodError(`Floo cannot build from image ref "${ref}"`, {
      hint: "pin a registry image reference Floo can pull, e.g. ghcr.io/example/pi-pod-base:latest",
    });
  }
  if (!/^\/[^\n\r]*$/.test(workdir)) {
    throw new PiPodError(`Floo workdir must be an absolute path, got "${workdir}"`);
  }
  return `FROM ${ref}\nWORKDIR ${workdir}\n`;
}

export class FlooProvider implements SandboxProvider {
  readonly name = "floo";
  readonly capabilities = FLOO_CAPABILITIES;

  private readonly config: FlooProviderConfig;
  private readonly apiKey: string | null;

  constructor(providerConfig: Record<string, unknown> = {}) {
    this.config = readProviderConfig(providerConfig);
    // Read once, at construction: server-side the credential lock swaps the
    // org's key into the environment only while the adapter is built.
    this.apiKey = process.env[PROVIDER_META.floo.credentialEnv] ?? null;
  }

  private client(): FlooClient {
    if (!this.apiKey) {
      throw new PiPodError("no Floo API key found", {
        hint: `export ${PROVIDER_META.floo.credentialEnv}=<key> in your shell (see ${PROVIDER_META.floo.dashboardUrl})`,
      });
    }
    return new FlooClient(this.config, this.apiKey);
  }

  async checkAuth(): Promise<void> {
    try {
      await this.client().call("list", { tags: {} });
    } catch (error) {
      mapError(error, "Floo authentication");
    }
  }

  async resolveImage(ref: string): Promise<ImageInfo | null> {
    // Floo has no registry lookup to ask: the image is built from
    // `FROM <ref>` at create time, and a ref Floo cannot pull fails there
    // with the builder's error. Reporting the ref as present is what lets a
    // launch reach that build instead of stopping at "cannot prepare".
    dockerfileOf(ref, "/workspace");
    return { ref, state: "built by Floo from the registry ref at create" };
  }

  async create(spec: SandboxSpec): Promise<Sandbox> {
    const client = this.client();
    try {
      const dockerfile = dockerfileOf(spec.image, spec.workdir);
      const deadline = Date.now() + IMAGE_BUILD_TIMEOUT_MS;
      for (;;) {
        const { fields } = await client.call("image", { dockerfile, seconds: WAIT_SECONDS });
        if (fields["built"] === true) break;
        if (Date.now() > deadline) {
          throw new PiPodError(`building the Floo image from "${spec.image}" timed out`, {
            hint: "the first build of an image takes minutes; a ref Floo cannot pull never finishes",
          });
        }
      }
      const app = await client.call("app", { name: this.config.app, create_if_missing: true });
      const network = networkOf(spec);
      const idleMinutes =
        spec.idleTimeoutMinutes > 0
          ? Math.min(spec.idleTimeoutMinutes, FLOO_CAPABILITIES.idleAutoStopMaxMinutes!)
          : FLOO_CAPABILITIES.idleAutoStopMaxMinutes!;
      const created = await client.call("create", {
        app_id: app.fields["app_id"],
        timeout: PERSISTENT_SECONDS,
        dockerfile,
        persistent: true,
        keep_warm: idleMinutes * 60,
        env: scopeEnv(spec.env),
        ...(network === undefined ? {} : { network }),
        ...sizeOf(spec),
      });
      const id = created.fields["sandbox_id"];
      if (typeof id !== "string" || id === "") {
        throw new PiPodError("Floo's create answer named no sandbox");
      }
      const sandbox = new FlooSandbox(id, client, spec.env);
      await sandbox.setLabels(spec.labels);
      await client.call("mkdir", { sandbox_id: id, path: spec.workdir, parents: true });
      return sandbox;
    } catch (error) {
      return mapError(error, "creating a Floo sandbox");
    }
  }

  async list(labels: Record<string, string>): Promise<SandboxInfo[]> {
    const client = this.client();
    try {
      const { fields } = await client.call("list", { tags: tagsOf(labels) });
      const ids = Array.isArray(fields["sandboxes"]) ? fields["sandboxes"] : [];
      const infos: SandboxInfo[] = [];
      for (const id of ids) {
        if (typeof id !== "string") continue;
        const tags = await client.call("get_tags", { sandbox_id: id });
        const found =
          tags.fields["tags"] !== null && typeof tags.fields["tags"] === "object"
            ? (tags.fields["tags"] as Record<string, string>)
            : {};
        const createdSec = Number(found["pi-pod/created"]);
        infos.push({
          id,
          labels: { ...found },
          // `list` only names unfinished sandboxes and cannot say paused
          // from running; "started" is the usable-until-proven-otherwise
          // reading, and a handle re-acquired by id tracks its own pauses.
          state: "started",
          ...(Number.isFinite(createdSec) && createdSec > 0
            ? { createdAt: new Date(createdSec * 1000).toISOString() }
            : {}),
        });
      }
      return infos;
    } catch (error) {
      return mapError(error, "listing Floo sandboxes");
    }
  }

  async get(id: string): Promise<Sandbox | null> {
    const client = this.client();
    try {
      await client.call("session", { sandbox_id: id });
      return new FlooSandbox(id, client);
    } catch (error) {
      if (error instanceof FlooWireError && error.notFound) return null;
      return mapError(error, `looking up Floo sandbox ${id}`);
    }
  }

  async archiveById(id: string, timeoutMs: number): Promise<void> {
    const sandbox = await this.get(id);
    if (sandbox) await sandbox.archive(timeoutMs);
  }

  async deleteById(id: string): Promise<void> {
    const sandbox = await this.get(id);
    if (sandbox) await sandbox.delete();
  }
}

export function createFlooProvider(providerConfig: Record<string, unknown> = {}): SandboxProvider {
  return new FlooProvider(providerConfig);
}

interface OutputChunk {
  fd: number;
  data: Uint8Array;
}

/** Split an `output`/`run` answer into its fd-tagged chunks. */
function chunksOf(answer: WireAnswer): OutputChunk[] {
  const raw = answer.fields["chunks"];
  if (!Array.isArray(raw)) return [];
  const chunks: OutputChunk[] = [];
  let start = 0;
  for (const entry of raw) {
    if (!Array.isArray(entry) || typeof entry[0] !== "number" || typeof entry[1] !== "number") {
      throw new PiPodError("Floo's output answer made no sense");
    }
    const [fd, size] = entry as [number, number];
    chunks.push({ fd, data: answer.payload.slice(start, start + size) });
    start += size;
  }
  return chunks;
}

class FlooSandbox implements Sandbox {
  readonly id: string;
  private baseEnv: Record<string, string>;
  /** This handle's own pause record: Floo cannot report paused vs running. */
  private paused = false;

  constructor(
    id: string,
    private readonly client: FlooClient,
    env?: Record<string, string>,
  ) {
    this.id = id;
    this.baseEnv = { ...(env ?? {}) };
  }

  private call(
    name: string,
    args: Record<string, unknown> = {},
    payload?: Uint8Array,
  ): Promise<WireAnswer> {
    return this.client.call(name, { sandbox_id: this.id, ...args }, payload);
  }

  async state(): Promise<SandboxState> {
    try {
      const { fields } = await this.call("wait", { seconds: 0 });
      if (typeof fields["exit_code"] === "number") return "gone";
      return this.paused ? "stopped" : "started";
    } catch (error) {
      if (error instanceof FlooWireError && error.notFound) return "gone";
      return mapError(error, `reading Floo sandbox ${this.id} state`);
    }
  }

  async waitUntilStarted(timeoutMs: number): Promise<void> {
    const deadline = Date.now() + timeoutMs;
    for (;;) {
      const state = await this.state();
      if (state === "started") return;
      if (state === "gone" || state === "error" || state === "archived") {
        throw new PiPodError(`sandbox ${this.id} cannot start (state: ${state})`);
      }
      if (Date.now() > deadline) {
        throw new PiPodError(
          `sandbox ${this.id} did not reach the started state within ${timeoutMs}ms (state: ${state})`,
        );
      }
      await new Promise((resolve) => setTimeout(resolve, 500));
    }
  }

  async start(_timeoutMs: number): Promise<void> {
    try {
      await this.call("resume");
      this.paused = false;
    } catch (error) {
      // Resuming a sandbox that was never paused is the already-started
      // case core races against; anything else is a real refusal.
      if (error instanceof FlooWireError && error.raised === "InvalidError" && !this.paused) return;
      mapError(error, `starting Floo sandbox ${this.id}`);
    }
  }

  rehydrateEnv(env: Record<string, string>): void {
    this.baseEnv = { ...env };
  }

  /** Start a command and stream its output until it ends. */
  private async run(
    argv: string[],
    opts: {
      cwd?: string;
      env?: Record<string, string>;
      timeoutMs?: number;
      pty?: { rows: number; cols: number };
      onChunk: (chunk: OutputChunk) => void;
      register?: (processId: string) => void;
    },
  ): Promise<{ exitCode: number | null; timedOut: boolean }> {
    const started = await this.call("run", {
      args: argv,
      workdir: opts.cwd ?? null,
      env: scopeEnv({ ...this.baseEnv, ...(opts.env ?? {}) }),
      timeout: opts.timeoutMs === undefined ? null : opts.timeoutMs / 1000,
      ...(opts.pty ? { pty: [opts.pty.rows, opts.pty.cols] } : {}),
    });
    const processId = started.fields["process_id"];
    if (typeof processId !== "string") {
      throw new PiPodError("Floo's run answer named no process");
    }
    opts.register?.(processId);
    let answer = started;
    let taken = typeof answer.fields["after"] === "number" ? answer.fields["after"] : 0;
    for (;;) {
      const chunks = chunksOf(answer);
      taken += chunks.length;
      for (const chunk of chunks) opts.onChunk(chunk);
      if (answer.fields["ended"] === true) {
        const code = answer.fields["returncode"];
        return {
          exitCode: typeof code === "number" ? code : null,
          timedOut: answer.fields["timed_out"] === true,
        };
      }
      answer = await this.call("output", {
        process_id: processId,
        after: taken,
        seconds: WAIT_SECONDS,
      });
      if (typeof answer.fields["after"] === "number" && answer.fields["after"] > taken) {
        taken = answer.fields["after"];
      }
    }
  }

  async exec(argv: string[], opts: ExecOpts = {}): Promise<ExecResult> {
    const captured: Uint8Array[] = [];
    try {
      const { exitCode, timedOut } = await this.run(argv, {
        cwd: opts.cwd,
        env: opts.env,
        timeoutMs: opts.timeoutMs,
        onChunk: ({ fd, data }) => {
          captured.push(data);
          if (fd === 2) opts.onStderr?.(data);
          else opts.onStdout?.(data);
        },
      });
      const total = captured.reduce((sum, chunk) => sum + chunk.length, 0);
      const joined = new Uint8Array(total);
      let offset = 0;
      for (const chunk of captured) {
        joined.set(chunk, offset);
        offset += chunk.length;
      }
      return {
        exitCode: exitCode ?? (timedOut ? 124 : 1),
        output: new TextDecoder().decode(joined),
      };
    } catch (error) {
      return mapError(error, `running a command in Floo sandbox ${this.id}`);
    }
  }

  async uploadFile(destPath: string, contents: Uint8Array, mode?: number): Promise<void> {
    try {
      await this.call("write", { path: destPath, mode: mode ?? null }, contents);
    } catch (error) {
      mapError(error, `uploading to ${destPath}`);
    }
  }

  async uploadLocalFile(
    sourcePath: string,
    destPath: string,
    opts: { mode?: number; signal?: AbortSignal } = {},
  ): Promise<void> {
    // The wire carries a file's bytes in the call itself, so a host file is
    // read whole; the native provider streams, this one cannot.
    const contents = await readFile(sourcePath, { signal: opts.signal });
    await this.uploadFile(destPath, contents, opts.mode);
  }

  async downloadFile(sourcePath: string): Promise<Uint8Array> {
    try {
      const { payload } = await this.call("read", { path: sourcePath });
      return payload;
    } catch (error) {
      return mapError(error, `downloading ${sourcePath}`);
    }
  }

  async openPty(opts: PtyOpenOpts): Promise<PtySession> {
    const session = new FlooPtySession(this.client, this.id);
    const running = this.run(opts.argv, {
      cwd: opts.cwd,
      env: opts.env,
      pty: { rows: opts.rows, cols: opts.cols },
      register: (processId) => session.attach(processId),
      onChunk: ({ data }) => session.emitData(data),
    });
    running.then(
      ({ exitCode }) => session.emitExit(exitCode),
      () => session.emitExit(null),
    );
    // Surface a refused start (bad argv, gone sandbox) to the caller instead
    // of as a PTY that exits silently.
    await session.started;
    return session;
  }

  async setLabels(labels: Record<string, string>): Promise<void> {
    try {
      // Floo's set_tags replaces the whole set; the contract here is a merge.
      const current = await this.call("get_tags");
      const existing =
        current.fields["tags"] !== null && typeof current.fields["tags"] === "object"
          ? (current.fields["tags"] as Record<string, string>)
          : {};
      await this.call("set_tags", { tags: tagsOf({ ...existing, ...labels }) });
    } catch (error) {
      mapError(error, `labelling Floo sandbox ${this.id}`);
    }
  }

  async stop(_timeoutMs: number): Promise<void> {
    try {
      await this.call("pause");
      this.paused = true;
    } catch (error) {
      if (error instanceof FlooWireError && error.notFound) return;
      if (error instanceof FlooWireError && error.raised === "InvalidError" && this.paused) return;
      mapError(error, `stopping Floo sandbox ${this.id}`);
    }
  }

  async applyRetention(_opts: { archiveAfterMinutes: number }): Promise<boolean> {
    // Retention is the fixed 24h persistent lifetime; nothing to align.
    return false;
  }

  async archive(timeoutMs: number): Promise<void> {
    // No cold storage to move to: archiving is the pause `stop()` already
    // does, bounded by the same 24h lifetime (declared in capabilities).
    await this.stop(timeoutMs);
  }

  async refreshActivity(): Promise<void> {
    // Floo's idle clock is the sandbox's own activity; there is no heartbeat
    // call to make, and exec/PTY traffic is that activity.
  }

  async delete(): Promise<void> {
    try {
      await this.call("terminate");
    } catch (error) {
      if (error instanceof FlooWireError && error.notFound) return;
      mapError(error, `deleting Floo sandbox ${this.id}`);
    }
  }
}

class FlooPtySession implements PtySession {
  private processId: string | null = null;
  private dataCb: ((data: Uint8Array) => void) | null = null;
  private exitCb: ((code: number | null) => void) | null = null;
  private pending: Uint8Array[] = [];
  private exitCode: number | null | undefined;
  private closed = false;
  private resolveStarted!: () => void;
  private rejectStarted!: (error: unknown) => void;
  readonly started: Promise<void>;

  constructor(
    private readonly client: FlooClient,
    private readonly sandboxId: string,
  ) {
    this.started = new Promise<void>((resolve, reject) => {
      this.resolveStarted = resolve;
      this.rejectStarted = reject;
    });
    // A start failure also reaches emitExit; keep the rejection handled for
    // callers who only watch onExit.
    this.started.catch(() => {});
  }

  get id(): string {
    return this.processId ?? "";
  }

  attach(processId: string): void {
    this.processId = processId;
    this.resolveStarted();
  }

  emitData(data: Uint8Array): void {
    if (this.dataCb) this.dataCb(data);
    else this.pending.push(data);
  }

  emitExit(code: number | null): void {
    if (this.processId === null) {
      this.rejectStarted(new PiPodError("opening a PTY in the Floo sandbox failed"));
    }
    this.exitCode = code;
    this.exitCb?.(code);
  }

  write(data: Uint8Array): void {
    if (!this.processId || data.length === 0) return;
    void this.client
      .call("stdin", { sandbox_id: this.sandboxId, process_id: this.processId, end: false }, data)
      .catch(() => {});
  }

  resize(cols: number, rows: number): void {
    if (!this.processId) return;
    void this.client
      .call("resize_pty", {
        sandbox_id: this.sandboxId,
        process_id: this.processId,
        rows,
        columns: cols,
      })
      .catch(() => {});
  }

  onData(cb: (data: Uint8Array) => void): void {
    this.dataCb = cb;
    for (const chunk of this.pending.splice(0)) cb(chunk);
  }

  onExit(cb: (code: number | null) => void): void {
    this.exitCb = cb;
    if (this.exitCode !== undefined) cb(this.exitCode);
  }

  close(): void {
    // No reattach on this provider (declared): closing ends the process
    // rather than leaving it running with nobody able to return to it.
    if (this.closed || !this.processId) return;
    this.closed = true;
    void this.client
      .call("kill", { sandbox_id: this.sandboxId, process_id: this.processId })
      .catch(() => {});
  }
}
