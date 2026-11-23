//! Assistant settings and the files the app and the MCP server share, in the user's config
//! folder (never in model files).

use serde::{Deserialize, Serialize};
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
    #[default]
    Anthropic,
    /// OpenAI chat completions API (OpenAI, Ollama, LM Studio, vLLM, OpenRouter, …)
    OpenAi,
    /// A coding agent that speaks the Agent Client Protocol (Claude Code, Codex, Gemini CLI, …),
    /// run as a child process. It uses the account that is signed in to that agent, so no API
    /// key is involved.
    Acp,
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
    /// Gemini CLI in ACP mode
    Gemini,
    /// any other ACP agent, from [`AcpCfg::command`]
    Custom,
}

impl AcpAgent {
    pub const ALL: [AcpAgent; 4] = [AcpAgent::Claude, AcpAgent::Codex, AcpAgent::Gemini, AcpAgent::Custom];

    pub fn label(self) -> &'static str {
        match self {
            AcpAgent::Claude => "Claude Code",
            AcpAgent::Codex => "Codex",
            AcpAgent::Gemini => "Gemini CLI",
            AcpAgent::Custom => "Custom",
        }
    }

    /// The command line (program and arguments) that starts the agent's ACP server on stdio,
    /// used when [`AcpCfg::command`] is empty.
    pub fn default_command(self) -> &'static str {
        match self {
            AcpAgent::Claude => "npx -y @zed-industries/claude-agent-acp",
            AcpAgent::Codex => "npx -y @zed-industries/codex-acp",
            AcpAgent::Gemini => "gemini --experimental-acp",
            AcpAgent::Custom => "",
        }
    }

    /// How to sign in to the agent (done once, in a terminal).
    pub fn login_hint(self) -> &'static str {
        match self {
            AcpAgent::Claude => "run `claude` in a terminal and sign in (/login)",
            AcpAgent::Codex => "run `codex login` in a terminal",
            AcpAgent::Gemini => "run `gemini` in a terminal and sign in",
            AcpAgent::Custom => "sign in with the agent's own login command",
        }
    }

    /// Environment variables dropped from the agent so that the signed-in account is used.
    pub fn key_env_vars(self) -> &'static [&'static str] {
        match self {
            AcpAgent::Claude => &["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"],
            AcpAgent::Codex => &["OPENAI_API_KEY", "CODEX_API_KEY"],
            AcpAgent::Gemini => &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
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
}

impl Default for AcpCfg {
    fn default() -> Self {
        AcpCfg { agent: AcpAgent::Claude, command: String::new(), account_only: true }
    }
}

impl AcpCfg {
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
        if let Some(a) = std::env::var_os("APPDATA") {
            v.push(PathBuf::from(a).join("npm"));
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
    std::env::join_paths(dirs).unwrap_or_default()
}

/// Finds a command: a path as given, else the first match on PATH and the extra folders.
pub fn find_exe(name: &str) -> Option<PathBuf> {
    let exts: &[&str] = if cfg!(windows) { &["", ".exe", ".cmd", ".bat"] } else { &[""] };
    if name.contains('/') || name.contains('\\') {
        return exts.iter().map(|e| PathBuf::from(format!("{name}{e}"))).find(|p| p.is_file());
    }
    std::env::split_paths(&child_path()).flat_map(|d| exts.iter().map(move |e| d.join(format!("{name}{e}")))).find(|p| p.is_file())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
#[derive(Default)]
pub struct ProviderCfg {
    pub model: String,
    pub base_url: String,
    /// stored in the config file; empty = use the environment variable
    pub api_key: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub provider: Provider,
    pub anthropic: ProviderCfg,
    pub openai: ProviderCfg,
    pub acp: AcpCfg,
    pub max_tokens: u32,
    /// most model <-> tool round trips per user message
    pub max_steps: u32,
    /// let MCP clients (Claude Desktop / Code, Cursor, …) drive the open model
    pub mcp_server: bool,
    pub mcp_port: u16,
}

pub const ANTHROPIC_MODELS: &[&str] = &["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"];
pub const DEFAULT_MCP_PORT: u16 = 27879;


impl Default for Settings {
    fn default() -> Self {
        Settings {
            provider: Provider::Anthropic,
            anthropic: ProviderCfg { model: "claude-sonnet-5-5".into(), base_url: "https://api.anthropic.com".into(), api_key: String::new() },
            openai: ProviderCfg { model: "gpt-4.1".into(), base_url: "https://api.openai.com/v1".into(), api_key: String::new() },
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
