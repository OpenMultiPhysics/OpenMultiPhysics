//! Assistant settings and the files the app and the MCP server share, in the user's config
//! folder (never in model files).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The per-user settings folder (`OMP_CONFIG_DIR` overrides it).
pub fn config_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("OMP_CONFIG_DIR") {
        return PathBuf::from(d);
    }
    let home = || std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
    if cfg!(target_os = "macos") {
        home().join("Library/Application Support/OpenMultiPhysics")
    } else if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_else(&home).join("OpenMultiPhysics")
    } else {
        std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).filter(|p| p.is_absolute()).unwrap_or_else(|| home().join(".config")).join("openmultiphysics")
    }
}

/// Where the running app leaves its port and token for MCP servers.
pub fn control_dir() -> PathBuf {
    config_dir().join("control")
}

/// Writes a file only the user can read.
pub fn write_private(path: &Path, content: &str) -> std::io::Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(path)?;
        // an existing file keeps its old mode: tighten it
        let _ = std::fs::set_permissions(path, std::os::unix::fs::PermissionsExt::from_mode(0o600));
        f.write_all(content.as_bytes())
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, content)
    }
}

/// A random hex token (OS-seeded hasher keys, time and a counter mixed in).
pub fn new_token() -> String {
    use std::hash::{BuildHasher, Hasher};
    let mut s = String::new();
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    for i in 0..4u64 {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u128(nanos);
        h.write_u64(i);
        h.write_u32(std::process::id());
        s += &format!("{:016x}", h.finish());
    }
    #[cfg(unix)]
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        use std::io::Read;
        let mut b = [0u8; 16];
        if f.read_exact(&mut b).is_ok() {
            s = b.iter().map(|x| format!("{x:02x}")).collect::<String>() + &s[..32];
        }
    }
    s
}

/// The port and token of a running app (written by it at start-up).
pub fn read_discovery() -> Option<(u16, String)> {
    let dir = control_dir();
    let port = std::fs::read_to_string(dir.join("current.port")).ok()?.lines().next()?.trim().parse::<u16>().ok()?;
    let token = std::fs::read_to_string(dir.join("token")).ok()?.trim().to_string();
    (!token.is_empty()).then_some((port, token))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Provider {
    Anthropic,
    /// OpenAI chat completions API (OpenAI, Ollama, LM Studio, vLLM, OpenRouter, …)
    OpenAi,
    /// A coding agent that speaks the Agent Client Protocol (Claude Code, Codex, Antigravity, …),
    /// run as a child process. It uses the account that is signed in to that agent, so no API
    /// key is involved. This is the default.
    #[default]
    Acp,
}

impl Provider {
    /// The two ways to use the assistant, for the mode dropdown: a signed-in ACP agent or
    /// an API key.
    pub fn mode_label(self) -> &'static str {
        match self {
            Provider::Acp => "Signed-in agent (ACP)",
            Provider::Anthropic | Provider::OpenAi => "API key",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Provider::Anthropic => "Anthropic (Claude)",
            Provider::OpenAi => "OpenAI-compatible",
            Provider::Acp => "Signed-in agent (ACP)",
        }
    }
}

/// Which ACP agent the [`Provider::Acp`] provider runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum AcpAgent {
    /// Claude Code, through Zed's ACP adapter
    #[default]
    Claude,
    /// Codex, through its ACP adapter
    Codex,
    /// Google Antigravity CLI in ACP mode
    #[serde(alias = "gemini")]
    Antigravity,
    /// any other ACP agent, from [`AcpCfg::command`]
    Custom,
}

impl AcpAgent {
    pub const ALL: [AcpAgent; 4] = [AcpAgent::Claude, AcpAgent::Codex, AcpAgent::Antigravity, AcpAgent::Custom];

    pub fn label(self) -> &'static str {
        match self {
            AcpAgent::Claude => "Claude Code",
            AcpAgent::Codex => "Codex",
            AcpAgent::Antigravity => "Antigravity",
            AcpAgent::Custom => "Custom",
        }
    }

    /// The command line (program and arguments) that starts the agent's ACP server on stdio,
    /// used when [`AcpCfg::command`] is empty.
    pub fn default_command(self) -> &'static str {
        match self {
            AcpAgent::Claude => "npx -y @zed-industries/claude-agent-acp",
            AcpAgent::Codex => "npx -y @zed-industries/codex-acp",
            AcpAgent::Antigravity => "agy acp",
            AcpAgent::Custom => "",
        }
    }

    /// How to sign in to the agent (done once, in a terminal).
    pub fn login_hint(self) -> &'static str {
        match self {
            AcpAgent::Claude => "run `claude` in a terminal and sign in (/login)",
            AcpAgent::Codex => "run `codex login` in a terminal",
            AcpAgent::Antigravity => "run `agy` (or `agy acp --login`) in a terminal and sign in",
            AcpAgent::Custom => "sign in with the agent's own login command",
        }
    }

    /// Environment variables dropped from the agent so that the signed-in account is used.
    pub fn key_env_vars(self) -> &'static [&'static str] {
        match self {
            AcpAgent::Claude => &["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"],
            AcpAgent::Codex => &["OPENAI_API_KEY", "CODEX_API_KEY"],
            AcpAgent::Antigravity => &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
            AcpAgent::Custom => &[],
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct AcpCfg {
    pub agent: AcpAgent,
    /// command line that starts the agent; empty = the agent's default
    pub command: String,
    /// drop the agent's API-key environment variables so the signed-in account is what runs
    pub account_only: bool,
    /// thinking token budget of the Claude Code agent (`MAX_THINKING_TOKENS`, 0 = off);
    /// medium to start with, `None` leaves the agent's default
    pub thinking_tokens: Option<u32>,
    /// the session options (model, thinking level) each agent offered last, by agent label
    pub offered: BTreeMap<String, Vec<AcpOption>>,
    /// the values picked for them: agent label, then option id
    pub chosen: BTreeMap<String, BTreeMap<String, String>>,
}

/// A session option an ACP agent offers, such as its model or thinking level.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AcpOption {
    pub id: String,
    pub name: String,
    /// "model" or "thought_level"
    pub category: String,
    /// the value of the running session
    pub current: String,
    /// value and display name
    pub values: Vec<(String, String)>,
}

impl Default for AcpCfg {
    fn default() -> Self {
        AcpCfg { agent: AcpAgent::Claude, command: String::new(), account_only: true, thinking_tokens: Some(CLAUDE_THINKING_MEDIUM), offered: BTreeMap::new(), chosen: BTreeMap::new() }
    }
}

impl AcpCfg {
    /// The value an option of the running agent is to have: the one picked if it is on offer,
    /// else for Claude Code a Sonnet model and medium thinking. `None` leaves the agent's own.
    pub fn wanted(&self, o: &AcpOption) -> Option<String> {
        let picked = self.chosen.get(self.agent.label()).and_then(|c| c.get(&o.id));
        if let Some(p) = picked.filter(|p| o.values.iter().any(|v| v.0 == **p)) {
            return Some(p.clone());
        }
        if self.agent != AcpAgent::Claude {
            return None;
        }
        let find = |want: &dyn Fn(&str) -> bool| o.values.iter().find(|v| want(&v.0.to_lowercase())).map(|v| v.0.clone());
        match o.category.as_str() {
            // the plain Sonnet before variants of it, such as the long-context one
            "model" => find(&|v| v == "sonnet").or_else(|| find(&|v| v.contains("sonnet") && !v.contains("1m"))).or_else(|| find(&|v| v.contains("sonnet"))),
            "thought_level" => find(&|v| v == "medium"),
            _ => None,
        }
    }

    /// What the agent process is started with (it is restarted when this changes). The session
    /// options are not part of it: they are changed in the running session.
    pub fn process_key(&self) -> String {
        let thinking = if self.agent == AcpAgent::Claude { self.thinking_tokens } else { None };
        format!("{:?}|{}|{}|{thinking:?}", self.agent, self.command_line(), self.account_only)
    }

    /// The command line in effect.
    pub fn command_line(&self) -> String {
        let c = self.command.trim();
        if c.is_empty() { self.agent.default_command().to_string() } else { c.to_string() }
    }

    /// Program and arguments of the command line.
    pub fn argv(&self) -> Vec<String> {
        split_args(&self.command_line())
    }

    /// The program, found on PATH and the usual install folders (a desktop app does not inherit
    /// the terminal's PATH).
    pub fn exe(&self) -> Option<PathBuf> {
        find_exe(self.argv().first()?)
    }
}

/// Splits a command line into words; single or double quotes group (no other escapes, so
/// Windows paths survive).
pub fn split_args(s: &str) -> Vec<String> {
    let mut out = vec![];
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut any = false;
    for c in s.chars() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), c) => cur.push(c),
            (None, '"' | '\'') => {
                quote = Some(c);
                any = true;
            }
            (None, c) if c.is_whitespace() => {
                if any || !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                    any = false;
                }
            }
            (None, c) => cur.push(c),
        }
    }
    if any || !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Folders that Node.js and its package managers install into on Windows, from the environment
/// (`get` reads a variable): Node's own installer, nvm-windows, Volta, fnm, npm's global folder,
/// Scoop and Chocolatey.
pub fn windows_node_dirs(get: &dyn Fn(&str) -> Option<String>) -> Vec<PathBuf> {
    let var = |k: &str| get(k).filter(|v| !v.trim().is_empty()).map(PathBuf::from);
    let mut v: Vec<PathBuf> = vec![];
    for k in ["ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"] {
        if let Some(p) = var(k) {
            v.push(p.join("nodejs"));
        }
    }
    v.push(PathBuf::from("C:\\Program Files\\nodejs"));
    if let Some(p) = var("LOCALAPPDATA") {
        v.push(p.join("Programs").join("nodejs"));
    }
    // nvm-windows keeps the active version behind a link
    if let Some(p) = var("NVM_SYMLINK") {
        v.push(p);
    }
    if let Some(p) = var("APPDATA") {
        v.push(p.join("npm"));
    }
    if let Some(p) = var("VOLTA_HOME") {
        v.push(p.join("bin"));
    }
    if let Some(p) = var("LOCALAPPDATA") {
        v.push(p.join("Volta").join("bin"));
    }
    if let Some(p) = var("FNM_DIR") {
        v.push(p.join("aliases").join("default"));
    }
    for k in ["APPDATA", "LOCALAPPDATA"] {
        if let Some(p) = var(k) {
            v.push(p.join("fnm").join("aliases").join("default"));
        }
    }
    if let Some(p) = var("USERPROFILE") {
        v.push(p.join("scoop").join("shims"));
    }
    if let Some(p) = var("ChocolateyInstall") {
        v.push(p.join("bin"));
    }
    // Windows folder names are case-insensitive
    let mut seen = std::collections::HashSet::new();
    v.retain(|p| seen.insert(p.to_string_lossy().replace('/', "\\").to_lowercase()));
    v
}

/// Folders that command-line agents and Node.js are commonly installed in but a desktop app's
/// PATH misses.
pub fn extra_bin_dirs() -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = vec![];
    if let Some(h) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from) {
        for d in [".local/bin", ".claude/local", ".npm-global/bin", ".bun/bin", ".volta/bin"] {
            v.push(h.join(d));
        }
        if let Ok(rd) = std::fs::read_dir(h.join(".nvm/versions/node")) {
            let mut vers: Vec<PathBuf> = rd.flatten().map(|e| e.path().join("bin")).collect();
            vers.sort();
            v.extend(vers.into_iter().rev());
        }
    }
    if cfg!(windows) {
        if let Some(p) = std::env::var_os("LOCALAPPDATA").map(PathBuf::from) {
            v.push(p.join("agy").join("bin"));
        }
        v.extend(windows_node_dirs(&|k| std::env::var(k).ok()));
        // nvm-windows: the installed versions, newest name first, when no version is linked
        if let Some(nvm) = std::env::var_os("NVM_HOME")
            && let Ok(rd) = std::fs::read_dir(nvm)
        {
            let mut vers: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.join("node.exe").is_file()).collect();
            vers.sort();
            v.extend(vers.into_iter().rev());
        }
    } else {
        for d in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"] {
            v.push(PathBuf::from(d));
        }
    }
    v
}

/// PATH for child processes: the app's own, then the extra folders.
pub fn child_path() -> std::ffi::OsString {
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    dirs.extend(extra_bin_dirs());
    let mut seen = std::collections::HashSet::new();
    dirs.retain(|d| seen.insert(d.clone()));
    std::env::join_paths(dirs).unwrap_or_default()
}

/// The extensions tried for a bare command name on Windows, in order: `.exe` first, then `.com`,
/// `.cmd` and `.bat` (only those can be started; scripts such as `.vbs` or the extensionless
/// shell scripts in Node's folder cannot). `pathext` is the PATHEXT variable: when it is set
/// it limits the list.
pub fn windows_exts(pathext: Option<&str>) -> Vec<&'static str> {
    const ORDER: [&str; 4] = [".exe", ".com", ".cmd", ".bat"];
    let listed: Vec<String> = pathext.unwrap_or("").split(';').map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty()).collect();
    let v: Vec<&'static str> = ORDER.iter().copied().filter(|e| listed.is_empty() || listed.iter().any(|l| l == e)).collect();
    if v.is_empty() { ORDER.to_vec() } else { v }
}

/// Looks `name` up: as a path when it has a folder part, else in `dirs` in order. With `windows`
/// the name gets the extensions of [`windows_exts`] (a name that already ends in one is used as
/// is), never the bare name, so `npx` finds `npx.cmd` and not the shell script `npx`.
pub fn resolve_program(name: &str, dirs: &[PathBuf], windows: bool, pathext: Option<&str>, is_file: &dyn Fn(&Path) -> bool) -> Option<PathBuf> {
    let names: Vec<String> = if windows {
        let exts = windows_exts(pathext);
        let lower = name.to_ascii_lowercase();
        if exts.iter().any(|e| lower.ends_with(e)) { vec![name.to_string()] } else { exts.iter().map(|e| format!("{name}{e}")).collect() }
    } else {
        vec![name.to_string()]
    };
    if name.contains('/') || name.contains('\\') {
        return names.iter().map(PathBuf::from).find(|p| is_file(p));
    }
    dirs.iter().flat_map(|d| names.iter().map(move |n| d.join(n))).find(|p| is_file(p))
}

/// Finds a command: a path as given, else the first match on PATH and the extra folders.
pub fn find_exe(name: &str) -> Option<PathBuf> {
    let dirs: Vec<PathBuf> = std::env::split_paths(&child_path()).collect();
    let pathext = std::env::var("PATHEXT").ok();
    resolve_program(name, &dirs, cfg!(windows), pathext.as_deref(), &|p| p.is_file())
}

/// `CREATE_NO_WINDOW`: a child process of a GUI program gets no console window.
pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// How a resolved program is started.
#[derive(Debug, PartialEq, Eq)]
pub enum Launch {
    /// the program itself, with the arguments quoted by the standard library
    Direct,
    /// a `.cmd` / `.bat` file, which `CreateProcess` cannot run: `cmd.exe` is started with this
    /// raw argument string (`/d /s /c "…"`)
    Batch(String),
}

/// Whether `exe` is a batch file (by its extension).
pub fn is_batch(exe: &str) -> bool {
    let l = exe.to_ascii_lowercase();
    l.ends_with(".cmd") || l.ends_with(".bat")
}

/// One argument for a `cmd.exe` command line, quoted when it needs it. Characters that cannot
/// be passed to a batch file safely (a double quote, `%` which `cmd` expands even inside quotes,
/// line breaks) are refused, as the standard library does (CVE-2024-24576).
pub fn quote_cmd_arg(a: &str, always: bool) -> Result<String, String> {
    if let Some(c) = a.chars().find(|c| matches!(c, '"' | '%' | '\r' | '\n' | '\0')) {
        return Err(format!("`{}` cannot be passed to a .cmd/.bat program because of the character {c:?}", a.escape_debug()));
    }
    let special = a.is_empty() || a.chars().any(|c| c.is_whitespace() || "&|<>^(),;=".contains(c));
    if !(always || special) {
        return Ok(a.to_string());
    }
    // backslashes before the closing quote would escape it for the program's own parser
    let trail = a.len() - a.trim_end_matches('\\').len();
    Ok(format!("\"{a}{}\"", "\\".repeat(trail)))
}

/// The raw arguments that run a batch file through `cmd.exe`: `/d /s /c "<program> <args…>"`
/// (`/s` makes `cmd` strip exactly the outer quotes).
pub fn batch_command_line(exe: &str, args: &[String]) -> Result<String, String> {
    let mut line = quote_cmd_arg(exe, true)?;
    for a in args {
        line.push(' ');
        line += &quote_cmd_arg(a, false)?;
    }
    Ok(format!("/d /s /c \"{line}\""))
}

/// How to start `exe` with `args`.
pub fn plan_launch(exe: &str, args: &[String]) -> Result<Launch, String> {
    if is_batch(exe) { batch_command_line(exe, args).map(Launch::Batch) } else { Ok(Launch::Direct) }
}

/// A command for `exe` with `args`. On Windows batch files go through `cmd.exe` and the console
/// window is suppressed; elsewhere it is the plain command.
pub fn command(exe: &Path, args: &[String]) -> Result<std::process::Command, String> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let mut cmd = match plan_launch(&exe.to_string_lossy(), args)? {
            Launch::Direct => {
                let mut c = std::process::Command::new(exe);
                c.args(args);
                c
            }
            Launch::Batch(line) => {
                let shell = std::env::var_os("COMSPEC").map(PathBuf::from).filter(|p| p.is_file()).or_else(|| std::env::var_os("SystemRoot").map(|r| PathBuf::from(r).join("System32").join("cmd.exe")).filter(|p| p.is_file())).unwrap_or_else(|| PathBuf::from("cmd.exe"));
                let mut c = std::process::Command::new(shell);
                c.raw_arg(line);
                c
            }
        };
        cmd.creation_flags(CREATE_NO_WINDOW);
        Ok(cmd)
    }
    #[cfg(not(windows))]
    {
        let mut c = std::process::Command::new(exe);
        c.args(args);
        Ok(c)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
#[derive(Default)]
pub struct ProviderCfg {
    pub model: String,
    pub base_url: String,
    /// stored in the config file; empty = use the environment variable
    pub api_key: String,
    /// thinking (reasoning) effort; empty = the model's default
    pub effort: String,
    /// sampling temperature (OpenAI-compatible servers); `None` = the server's default
    pub temperature: Option<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// the mode in use; new settings start with the ACP agent
    pub provider: Provider,
    /// the user picked `provider` (or it was migrated), so a missing or default value is not
    /// mistaken for a choice
    pub provider_chosen: bool,
    /// the API-key provider that the "API key" mode uses (Anthropic or OpenAI-compatible)
    pub api_provider: Provider,
    pub anthropic: ProviderCfg,
    pub openai: ProviderCfg,
    pub acp: AcpCfg,
    pub max_tokens: u32,
    /// most model <-> tool round trips per user message
    pub max_steps: u32,
    /// let MCP clients (Claude Desktop / Code, Antigravity, Cursor, …) drive the open model
    pub mcp_server: bool,
    pub mcp_port: u16,
}

pub const ANTHROPIC_MODELS: &[&str] = &["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5", "claude-fable-5-2"];

/// Effort levels offered for OpenAI-compatible reasoning models.
pub const OPENAI_EFFORTS: &[&str] = &["low", "medium", "high"];

/// The effort levels an Anthropic model accepts (none: the model has no effort setting).
pub fn anthropic_efforts(model: &str) -> &'static [&'static str] {
    let is = |p: &[&str]| p.iter().any(|p| model.starts_with(p));
    if is(&["claude-fable-5", "claude-mythos-5", "claude-opus-5", "claude-sonnet-5", "claude-haiku-5", "claude-opus-4-7", "claude-opus-4-8"]) {
        &["low", "medium", "high", "xhigh", "max"]
    } else if is(&["claude-opus-4-6", "claude-sonnet-4-6"]) {
        &["low", "medium", "high", "max"]
    } else if is(&["claude-opus-4-5"]) {
        &["low", "medium", "high"]
    } else {
        &[]
    }
}
/// The thinking budget that stands for "medium" with the Claude Code agent.
pub const CLAUDE_THINKING_MEDIUM: u32 = 10_000;
pub const DEFAULT_MCP_PORT: u16 = 27879;


impl Default for Settings {
    fn default() -> Self {
        Settings {
            provider: Provider::Acp,
            provider_chosen: false,
            api_provider: Provider::Anthropic,
            anthropic: ProviderCfg { model: "claude-sonnet-5-5".into(), base_url: "https://api.anthropic.com".into(), api_key: String::new(), ..Default::default() },
            openai: ProviderCfg { model: "gpt-4.1".into(), base_url: "https://api.openai.com/v1".into(), api_key: String::new(), ..Default::default() },
            acp: AcpCfg::default(),
            max_tokens: 8192,
            max_steps: 30,
            mcp_server: true,
            mcp_port: DEFAULT_MCP_PORT,
        }
    }
}

impl Settings {
    pub fn path() -> PathBuf {
        config_dir().join("assistant.json")
    }

    pub fn load() -> Self {
        let mut s: Settings = std::fs::read_to_string(Self::path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
        let d = Settings::default();
        if s.api_provider == Provider::Acp {
            s.api_provider = Provider::Anthropic;
        }
        // Settings saved before the ACP default existed always carry a provider, chosen or not.
        // Anthropic without any key was never usable, so it can only be the old default: move it
        // to ACP. Any other provider (or Anthropic with a key) was set up by the user.
        if !s.provider_chosen {
            let has_key = !s.anthropic.api_key.trim().is_empty() || std::env::var("ANTHROPIC_API_KEY").is_ok_and(|v| !v.trim().is_empty());
            if s.provider == Provider::Anthropic && !has_key {
                s.provider = Provider::Acp;
            } else if s.provider != Provider::Acp {
                s.provider_chosen = true;
                s.api_provider = s.provider;
            }
        }
        for (c, dc) in [(&mut s.anthropic, &d.anthropic), (&mut s.openai, &d.openai)] {
            if c.model.is_empty() {
                c.model = dc.model.clone();
            }
            if c.base_url.is_empty() {
                c.base_url = dc.base_url.clone();
            }
        }
        s
    }

    /// Switches to the ACP agent mode or to the API-key mode (with the provider last used there).
    pub fn set_acp_mode(&mut self, acp: bool) {
        if acp {
            if self.provider != Provider::Acp {
                self.api_provider = self.provider;
            }
            self.provider = Provider::Acp;
        } else if self.provider == Provider::Acp {
            self.provider = if self.api_provider == Provider::Acp { Provider::Anthropic } else { self.api_provider };
        }
        self.provider_chosen = true;
    }

    /// Selects the API-key provider (and the API-key mode).
    pub fn set_api_provider(&mut self, p: Provider) {
        if p != Provider::Acp {
            self.api_provider = p;
        }
        self.provider = p;
        self.provider_chosen = true;
    }

    pub fn save(&self) -> Result<(), String> {
        let t = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        write_private(&Self::path(), &t).map_err(|e| format!("{}: {e}", Self::path().display()))
    }

    /// The API settings of the provider (the ACP provider has none and gets the Anthropic ones,
    /// which nothing reads for it).
    pub fn active(&self) -> &ProviderCfg {
        match self.provider {
            Provider::Anthropic | Provider::Acp => &self.anthropic,
            Provider::OpenAi => &self.openai,
        }
    }

    pub fn active_mut(&mut self) -> &mut ProviderCfg {
        match self.provider {
            Provider::Anthropic | Provider::Acp => &mut self.anthropic,
            Provider::OpenAi => &mut self.openai,
        }
    }

    /// Environment variables tried when no key is stored.
    pub fn key_env_vars(&self) -> &'static [&'static str] {
        match self.provider {
            Provider::Anthropic | Provider::Acp => &["ANTHROPIC_API_KEY"],
            Provider::OpenAi => &["OPENAI_API_KEY", "OMP_LLM_API_KEY"],
        }
    }

    /// The effort to send with an API request: the chosen one, if the model accepts it.
    pub fn effort(&self) -> Option<&str> {
        let c = self.active();
        let offered = match self.provider {
            Provider::Anthropic => anthropic_efforts(&c.model),
            Provider::OpenAi => OPENAI_EFFORTS,
            Provider::Acp => &[],
        };
        offered.contains(&c.effort.as_str()).then_some(c.effort.as_str())
    }

    /// The key to use: the stored one, else the environment's.
    pub fn api_key(&self) -> Option<String> {
        if self.provider == Provider::Acp {
            return None;
        }
        let k = self.active().api_key.trim();
        if !k.is_empty() {
            return Some(k.to_string());
        }
        self.key_env_vars().iter().find_map(|v| std::env::var(v).ok().map(|x| x.trim().to_string()).filter(|x| !x.is_empty()))
    }

    /// Whether the assistant can be used now: a key (or local server), or the agent's program found.
    pub fn ready(&self) -> bool {
        match self.provider {
            Provider::Acp => self.acp.exe().is_some(),
            Provider::OpenAi => self.api_key().is_some() || self.is_local(),
            Provider::Anthropic => self.api_key().is_some(),
        }
    }

    /// Whether the base URL is a machine-local server (no key needed).
    pub fn is_local(&self) -> bool {
        let u = self.active().base_url.to_lowercase();
        ["://localhost", "://127.0.0.1", "://[::1]", "://0.0.0.0", "://host.docker.internal"].iter().any(|p| u.contains(p))
    }

    /// Where the key comes from, for the settings page.
    pub fn key_source(&self) -> String {
        if self.provider == Provider::Acp {
            return format!("none: {} uses its signed-in account", self.acp.agent.label());
        }
        if !self.active().api_key.trim().is_empty() {
            "saved key".into()
        } else if let Some(v) = self.key_env_vars().iter().find(|v| std::env::var(v).ok().is_some_and(|x| !x.trim().is_empty())) {
            format!("environment variable {v}")
        } else if self.is_local() {
            "none needed (local server)".into()
        } else {
            format!("none: set a key or the environment variable {}", self.key_env_vars()[0])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn norm(p: &Path) -> String {
        p.to_string_lossy().replace('\\', "/")
    }

    #[test]
    fn windows_exts_order_and_pathext() {
        assert_eq!(windows_exts(None), vec![".exe", ".com", ".cmd", ".bat"]);
        assert_eq!(windows_exts(Some(".COM;.EXE;.BAT;.CMD;.VBS;.JS")), vec![".exe", ".com", ".cmd", ".bat"]);
        assert_eq!(windows_exts(Some(".CMD;.EXE")), vec![".exe", ".cmd"]);
        assert_eq!(windows_exts(Some(".VBS")), vec![".exe", ".com", ".cmd", ".bat"]);
    }

    #[test]
    fn windows_resolution_skips_extensionless_script() {
        let dirs = vec![PathBuf::from("C:/Node"), PathBuf::from("C:/Other")];
        // Node's folder holds the shell script `npx` and `npx.cmd`
        let has = |p: &Path| ["C:/Node/npx", "C:/Node/npx.cmd", "C:/Other/npx.exe"].contains(&norm(p).as_str());
        // the first folder wins, and inside it the cmd, never the bare script
        assert_eq!(resolve_program("npx", &dirs, true, None, &has).map(|p| norm(&p)), Some("C:/Node/npx.cmd".into()));
        // .exe beats .cmd within one folder
        let both = |p: &Path| ["C:/Node/tool.cmd", "C:/Node/tool.exe"].contains(&norm(p).as_str());
        assert_eq!(resolve_program("tool", &dirs, true, None, &both).map(|p| norm(&p)), Some("C:/Node/tool.exe".into()));
        // the bare script alone is not a program on Windows
        let only_script = |p: &Path| norm(p) == "C:/Node/npx";
        assert_eq!(resolve_program("npx", &dirs, true, None, &only_script), None);
        // but it is where there are no extensions
        assert_eq!(resolve_program("npx", &dirs, false, None, &only_script).map(|p| norm(&p)), Some("C:/Node/npx".into()));
        // a name with a runnable extension is used as is
        let cmd = |p: &Path| norm(p) == "C:/Node/npx.cmd";
        assert_eq!(resolve_program("npx.cmd", &dirs, true, None, &cmd).map(|p| norm(&p)), Some("C:/Node/npx.cmd".into()));
        // PATHEXT limits the choice
        assert_eq!(resolve_program("npx", &dirs, true, Some(".EXE"), &has).map(|p| norm(&p)), Some("C:/Other/npx.exe".into()));
    }

    #[test]
    fn explicit_paths_are_not_searched() {
        let has = |p: &Path| norm(p) == "D:/tools/agent.cmd";
        assert_eq!(resolve_program("D:\\tools\\agent", &[PathBuf::from("C:/x")], true, None, &has).map(|p| norm(&p)), Some("D:/tools/agent.cmd".into()));
        assert_eq!(resolve_program("D:\\tools\\other", &[], true, None, &has), None);
    }

    #[test]
    fn node_dirs_on_windows() {
        let env: HashMap<&str, &str> = [
            ("ProgramFiles", "C:\\Program Files"),
            ("APPDATA", "C:\\Users\\me\\AppData\\Roaming"),
            ("LOCALAPPDATA", "C:\\Users\\me\\AppData\\Local"),
            ("NVM_SYMLINK", "C:\\nvm4w\\nodejs"),
            ("VOLTA_HOME", "D:\\Volta"),
            ("FNM_DIR", "D:\\fnm"),
        ]
        .into_iter()
        .collect();
        let dirs: Vec<String> = windows_node_dirs(&|k| env.get(k).map(|v| v.to_string())).iter().map(|p| norm(p)).collect();
        for want in ["C:/Program Files/nodejs", "C:/Users/me/AppData/Roaming/npm", "C:/nvm4w/nodejs", "D:/Volta/bin", "C:/Users/me/AppData/Local/Volta/bin", "D:/fnm/aliases/default", "C:/Users/me/AppData/Roaming/fnm/aliases/default"] {
            assert!(dirs.iter().any(|d| d == want), "missing {want} in {dirs:?}");
        }
        // no duplicates even though ProgramFiles and the fallback name the same folder
        let n = dirs.iter().filter(|d| d.as_str() == "C:/Program Files/nodejs").count();
        assert_eq!(n, 1, "{dirs:?}");
    }

    #[test]
    fn cmd_quoting() {
        assert_eq!(quote_cmd_arg("-y", false).unwrap(), "-y");
        assert_eq!(quote_cmd_arg("@zed-industries/claude-agent-acp", false).unwrap(), "@zed-industries/claude-agent-acp");
        assert_eq!(quote_cmd_arg("a b", false).unwrap(), "\"a b\"");
        assert_eq!(quote_cmd_arg("a&b", false).unwrap(), "\"a&b\"");
        assert_eq!(quote_cmd_arg("", false).unwrap(), "\"\"");
        assert_eq!(quote_cmd_arg("C:\\dir \\", false).unwrap(), "\"C:\\dir \\\\\"");
        assert_eq!(quote_cmd_arg("C:\\x\\npx.cmd", true).unwrap(), "\"C:\\x\\npx.cmd\"");
        for bad in ["a\"b", "%PATH%", "a\nb", "a\rb"] {
            assert!(quote_cmd_arg(bad, false).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn batch_launch() {
        let args = vec!["-y".to_string(), "@zed-industries/claude-agent-acp".to_string()];
        let line = batch_command_line("C:\\Program Files\\nodejs\\npx.cmd", &args).unwrap();
        assert_eq!(line, "/d /s /c \"\"C:\\Program Files\\nodejs\\npx.cmd\" -y @zed-industries/claude-agent-acp\"");
        assert_eq!(plan_launch("C:\\x\\NPX.CMD", &args).unwrap(), Launch::Batch("/d /s /c \"\"C:\\x\\NPX.CMD\" -y @zed-industries/claude-agent-acp\"".into()));
        assert_eq!(plan_launch("C:\\x\\a.bat", &[]).unwrap(), Launch::Batch("/d /s /c \"\"C:\\x\\a.bat\"\"".into()));
        assert_eq!(plan_launch("C:\\x\\agy.exe", &args).unwrap(), Launch::Direct);
        assert!(batch_command_line("C:\\x\\a.cmd", &["a\"&calc".to_string()]).is_err());
    }

    #[test]
    fn settings_default_to_acp() {
        assert_eq!(Settings::default().provider, Provider::Acp);
        let s: Settings = serde_json::from_str("{}").unwrap();
        assert_eq!(s.provider, Provider::Acp);
        assert_eq!(s.api_provider, Provider::Anthropic);
    }

    #[test]
    fn mode_switch_remembers_api_provider() {
        let mut s = Settings::default();
        s.set_api_provider(Provider::OpenAi);
        assert_eq!(s.provider, Provider::OpenAi);
        s.set_acp_mode(true);
        assert_eq!(s.provider, Provider::Acp);
        s.set_acp_mode(false);
        assert_eq!(s.provider, Provider::OpenAi);
        assert!(s.provider_chosen);
    }

    #[test]
    fn antigravity_acp_agent_defaults() {
        assert!(AcpAgent::ALL.contains(&AcpAgent::Antigravity));
        assert_eq!(AcpAgent::Antigravity.label(), "Antigravity");
        assert_eq!(AcpAgent::Antigravity.default_command(), "agy acp");
        assert!(AcpAgent::Antigravity.login_hint().contains("agy"));
        assert_eq!(AcpAgent::Antigravity.key_env_vars(), &["GEMINI_API_KEY", "GOOGLE_API_KEY"]);
        let json = serde_json::to_string(&AcpAgent::Antigravity).unwrap();
        assert_eq!(json, "\"antigravity\"");
        assert_eq!(serde_json::from_str::<AcpAgent>(&json).unwrap(), AcpAgent::Antigravity);
        let cfg = AcpCfg { agent: AcpAgent::Antigravity, ..Default::default() };
        assert_eq!(cfg.command_line(), "agy acp");
        assert_eq!(cfg.argv(), vec!["agy", "acp"]);
    }
}
