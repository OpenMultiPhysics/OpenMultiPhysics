//! Setup and usage instructions for the AI assistant and for connecting MCP clients (shown on the
//! Info tab of the app's assistant window with copy buttons; `omp/README.md` carries the same text).

use super::config::AcpAgent;
use super::tools::tool_defs;

pub const GROUP_APP: &str = "Using the assistant in this window";
pub const GROUP_MCP: &str = "Connecting other assistants (MCP)";

pub enum Item {
    Text(String),
    /// a block of text to copy: (label, content)
    Code(String, String),
}

pub struct Section {
    /// the heading the section belongs to (consecutive sections share one)
    pub group: &'static str,
    pub title: String,
    pub items: Vec<Item>,
}

/// How the MCP server is started: the program and the arguments that come before any option.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McpCommand {
    pub exe: String,
    pub args: Vec<String>,
}

impl McpCommand {
    /// The command as one line for a terminal (the program quoted when its path has a space).
    pub fn line(&self) -> String {
        let mut s = if self.exe.contains(' ') { format!("\"{}\"", self.exe) } else { self.exe.clone() };
        for a in &self.args {
            s.push(' ');
            s += a;
        }
        s
    }
}

/// How to start the MCP server of this installation: `omp-mcp` from the package roots (next to the executable or
/// next to the macOS `.app` bundle) when it is installed there, else `omp-cli mcp` from the same roots (a build
/// tree has no `omp-mcp`), else the bare name `omp-mcp`.
pub fn mcp_command() -> McpCommand {
    let ext = if cfg!(windows) { ".exe" } else { "" };
    let roots = crate::platform::roots();
    for (name, args) in [("omp-mcp", &[][..]), ("omp-cli", &["mcp"][..])] {
        if let Some(p) = roots.iter().map(|r| r.join(format!("{name}{ext}"))).find(|p| p.exists()) {
            return McpCommand { exe: p.display().to_string(), args: args.iter().map(|a| a.to_string()).collect() };
        }
    }
    McpCommand { exe: format!("omp-mcp{ext}"), args: Vec::new() }
}

fn text(s: &str) -> Item {
    Item::Text(s.to_string())
}

fn code(label: &str, s: impl Into<String>) -> Item {
    Item::Code(label.to_string(), s.into())
}

fn json_config(cmd: &McpCommand) -> String {
    let e = serde_json::to_string(&cmd.exe).unwrap_or_else(|_| "\"omp-mcp\"".into());
    let a = serde_json::to_string(&cmd.args).unwrap_or_else(|_| "[]".into());
    format!(
        "{{\n  \"mcpServers\": {{\n    \"openmultiphysics\": {{\n      \"command\": {e},\n      \"args\": {a}\n    }}\n  }}\n}}"
    )
}

pub fn sections(cmd: &McpCommand) -> Vec<Section> {
    let quoted = cmd.line();
    let tools = tool_defs()
        .iter()
        .map(|d| format!("{}: {}", d.name, d.description.split(". ").next().unwrap_or("").trim_end_matches('.')))
        .collect::<Vec<_>>()
        .join("\n");
    vec![
        Section {
            group: GROUP_APP,
            title: "Two ways to run the assistant".into(),
            items: vec![
                text(
                    "The mode dropdown at the top of the Chat tab switches between them; the choice is saved and applies to your next message.",
                ),
                text(
                    "Signed-in agent (ACP), the default: the app starts a coding agent (Claude Code through Zed's adapter, or Codex / Antigravity) as a background program that speaks the Agent Client Protocol. It uses the account you are signed in with, so no API key is needed. The agent edits the model through the MCP endpoint of this app; any other tool it asks for (files, terminal) is refused.",
                ),
                text(
                    "API key: the app calls the model's HTTP API itself (Anthropic, or any OpenAI-compatible server such as OpenAI, Ollama, LM Studio, OpenRouter) and runs the tool loop. It needs a key, except for a local server.",
                ),
                text(
                    "Either way the assistant edits the model open in this window, and every change can be undone with Ctrl/Cmd+Z.",
                ),
            ],
        },
        Section {
            group: GROUP_APP,
            title: "Set up Claude Code (ACP)".into(),
            items: vec![
                text(
                    "1. Install Node.js (an LTS version), which provides npx. Download it from https://nodejs.org and keep the installer's default of adding it to PATH. Restart OpenMultiPhysics afterwards so it sees the new PATH. Check in a terminal (PowerShell or Command Prompt on Windows):",
                ),
                code("terminal", "node --version\nnpx --version"),
                text(
                    "2. Sign in once with your Claude account (a Pro or Max plan, or a Console account). Install Claude Code if you do not have it, start it and use /login:",
                ),
                code("terminal", "npm install -g @anthropic-ai/claude-code\nclaude"),
                text(
                    "3. Optional check that the agent starts: this downloads the adapter on the first run (a minute) and then waits silently for input; stop it with Ctrl+C.",
                ),
                code("terminal", AcpAgent::Claude.default_command()),
                text(
                    "4. Choose \"Signed-in agent (ACP)\" in the mode dropdown of the Chat tab and send a message. The first message starts the agent, which takes a few seconds.",
                ),
                text(
                    "Settings > Agent shows the command in use and whether its program was found. \"Use the signed-in account\" hides ANTHROPIC_API_KEY from the agent: agents prefer a key in the environment over the login, and this makes your plan pay for the requests instead.",
                ),
            ],
        },
        Section {
            group: GROUP_APP,
            title: "Windows notes".into(),
            items: vec![
                text(
                    "The app finds npx through PATH and the usual Node.js locations: %ProgramFiles%\\nodejs, %APPDATA%\\npm, nvm-windows (NVM_SYMLINK / NVM_HOME), Volta, fnm, Scoop and Chocolatey. It starts npx.cmd (a .cmd launcher) through cmd.exe, without opening a console window.",
                ),
                text(
                    "If it still reports that Node.js was not found, find the folder that holds npx.cmd (run `where npx` in a terminal) and put the full path in Settings > Agent > Command, for example:",
                ),
                code(
                    "Settings > Command",
                    "\"C:\\Program Files\\nodejs\\npx.cmd\" -y @zed-industries/claude-agent-acp",
                ),
            ],
        },
        Section {
            group: GROUP_APP,
            title: "Other agents (Codex, Antigravity, custom)".into(),
            items: vec![
                text(
                    "Pick the agent in Settings (or in the Chat tab while in ACP mode). Each needs its own login once; the command can be changed in Settings.",
                ),
                code("Codex: sign in", "codex login"),
                code("Codex: command", AcpAgent::Codex.default_command()),
                text(
                    "Antigravity: install the Antigravity CLI (agy) from https://antigravity.google (~/.local/bin on macOS / Linux, %LOCALAPPDATA%\\agy\\bin on Windows), sign in once with your Google account, and pick Antigravity as the agent:",
                ),
                code("Antigravity: sign in", "agy acp --login"),
                code("Antigravity: command", AcpAgent::Antigravity.default_command()),
                text("Custom: any program that speaks ACP over stdin / stdout, written as a command line in Settings."),
            ],
        },
        Section {
            group: GROUP_APP,
            title: "Set up an API key".into(),
            items: vec![
                text(
                    "Choose \"API key\" in the mode dropdown of the Chat tab, then the provider. Enter the key and base URL in Settings, or leave the key empty and set an environment variable before starting the app. A key typed in Settings is stored in the settings folder (readable by your user only), never in model files.",
                ),
                text(
                    "Anthropic: create a key at https://console.anthropic.com (a Console account with credit; the Claude subscription is used through the ACP mode instead). Models: claude-sonnet-5-5 (default), claude-opus-5-5 (strongest), claude-haiku-5-5 (fastest).",
                ),
                code("macOS / Linux", "export ANTHROPIC_API_KEY=sk-ant-..."),
                code("Windows (PowerShell, then restart the app)", "setx ANTHROPIC_API_KEY \"sk-ant-...\""),
                text(
                    "OpenAI-compatible: any server with the chat-completions API and tool calling. The presets in Settings fill the base URL for OpenAI, Ollama and LM Studio (local servers need no key) and OpenRouter. For Ollama pull a model that supports tools:",
                ),
                code("terminal", "ollama pull llama3.1"),
                code("macOS / Linux", "export OPENAI_API_KEY=sk-..."),
            ],
        },
        Section {
            group: GROUP_APP,
            title: "Troubleshooting".into(),
            items: vec![
                text(
                    "\"Node.js was not found\" or \"cannot find npx\": install Node.js (step 1 above), restart the app, or give the full path to npx in Settings.",
                ),
                text(
                    "\"not signed in\": run `claude` in a terminal and use /login (Codex: `codex login`, Antigravity: `agy` or `agy acp --login`), then send the message again.",
                ),
                text(
                    "\"%1 is not a valid Win32 application\": a launcher script was started directly. Current versions start .cmd files through cmd.exe; if you still see it, set the command to the full path of npx.cmd (see Windows notes).",
                ),
                text(
                    "The agent edits an in-memory model instead of the open one: the MCP endpoint is off. Turn on \"Let MCP clients connect\" in Settings.",
                ),
                text(
                    "Nothing happens on the first message: the agent starts and may download its adapter; wait for the status line, or press Stop and try again.",
                ),
            ],
        },
        Section {
            group: GROUP_MCP,
            title: "How it works".into(),
            items: vec![
                text(
                    "MCP clients (Claude Desktop, Claude Code, Antigravity, Cursor and any other) launch the omp-mcp program and use the same tools as the assistant in this window: search the component library, add and wire components, set attributes, choose the study, validate, run it and read compact results.",
                ),
                text(
                    "With the app running and \"Let MCP clients connect\" on (Settings tab), they edit the open model live, so you watch the model map change, and every change can be undone in the app. Without the app they work on an in-memory model (open_model / save_model move it to and from files).",
                ),
            ],
        },
        Section {
            group: GROUP_MCP,
            title: "Claude Code".into(),
            items: vec![
                text(
                    "Add the server once (user scope makes it available in every project), then check it with /mcp inside Claude Code:",
                ),
                code("terminal", format!("claude mcp add --scope user openmultiphysics -- {quoted}")),
            ],
        },
        Section {
            group: GROUP_MCP,
            title: "Claude Desktop".into(),
            items: vec![
                text(
                    "Open Settings > Developer > Edit Config (the file is claude_desktop_config.json: ~/Library/Application Support/Claude/ on macOS, %APPDATA%\\Claude\\ on Windows), add the server, and restart Claude Desktop:",
                ),
                code("claude_desktop_config.json", json_config(cmd)),
            ],
        },
        Section {
            group: GROUP_MCP,
            title: "Antigravity".into(),
            items: vec![
                text(
                    "With the Antigravity CLI (agy), add the server once and verify with `agy mcp list` (or `/mcp` inside agy):",
                ),
                code("terminal", format!("agy mcp add openmultiphysics {quoted}")),
                text(
                    "Or edit mcp_config.json directly (global: ~/.gemini/config/mcp_config.json on macOS / Linux, %USERPROFILE%\\.gemini\\config\\mcp_config.json on Windows; workspace-local: .agents/mcp_config.json; in Antigravity IDE / App: agent panel '...' menu > MCP Servers > Manage MCP Servers > View raw config):",
                ),
                code("mcp_config.json", json_config(cmd)),
            ],
        },
        Section {
            group: GROUP_MCP,
            title: "Cursor".into(),
            items: vec![
                text(
                    "Add the server to ~/.cursor/mcp.json (all projects) or .cursor/mcp.json (one project), or use Settings > MCP > Add new server:",
                ),
                code("mcp.json", json_config(cmd)),
            ],
        },
        Section {
            group: GROUP_MCP,
            title: "Other MCP clients".into(),
            items: vec![
                text(
                    "Any client that starts MCP servers over stdio works: transport stdio (JSON-RPC 2.0, one message per line), command below, no arguments needed.",
                ),
                code("command", quoted.clone()),
                text(
                    "Protocol revisions 2025-11-25, 2025-06-18, 2025-03-26 and 2024-11-05 are served; the server answers initialize, tools/list, tools/call and ping, and ignores other notifications. A client that sends notifications/cancelled stops a running study.",
                ),
            ],
        },
        Section {
            group: GROUP_MCP,
            title: "Connecting to the running app".into(),
            items: vec![
                text(
                    "omp-mcp looks for the app on every tool call, so the order of starting does not matter. The app listens on 127.0.0.1 only (default port 27879, the next free one when taken) and every request must carry a token the app writes, readable by your user only, to the folder below when it starts.",
                ),
                code("discovery files", format!("{}\n  current.port, token", super::config::control_dir().display())),
                text(
                    "Options of omp-mcp: --headless never connect (in-memory model only); --connect PORT use that port (the token is still read from the token file or OMP_MCP_TOKEN); environment OMP_MCP_PORT / OMP_MCP_TOKEN; OMP_CONFIG_DIR moves the settings and discovery folder. The endpoint can be switched off on the Settings tab.",
                ),
                text(
                    "When no app answers, tool results begin with a note saying the model is an in-memory one. When the app starts, the next call switches to its open model (also with a note).",
                ),
            ],
        },
        Section {
            group: GROUP_MCP,
            title: "Example prompts".into(),
            items: vec![
                code("", "Load the slider-crank example, run it, and tell me the piston's maximum velocity."),
                code(
                    "",
                    "Build a mass on a spring with a damper: 2 kg, k = 5000 N/m, c = 20 Ns/m, released from 0.1 m. Run 2 s and report the oscillation frequency.",
                ),
                code(
                    "",
                    "Create a parametric study of the spring-mass model: k = 2000, 5000 and 10000 N/m as three cases, run them and compare the peak displacement.",
                ),
                code(
                    "",
                    "Find the first five natural frequencies of a 1 m steel cantilever beam, 20 mm square cross-section (modal study).",
                ),
                code("", "Check my model for errors and explain what is wrong with each one."),
                code(
                    "",
                    "Add a sinusoidal force of 50 N at 8 Hz to the tip of the beam and run a frequency sweep from 1 to 100 Hz.",
                ),
            ],
        },
        Section {
            group: GROUP_MCP,
            title: "Tools".into(),
            items: vec![
                text("Every tool works on the model in the app (or the in-memory model) and returns compact text."),
                code("", tools),
            ],
        },
    ]
}

/// The sections as plain text (for logs and the README generator).
pub fn plain(cmd: &McpCommand) -> String {
    let mut s = String::new();
    let mut group = "";
    for sec in sections(cmd) {
        if sec.group != group {
            group = sec.group;
            s += &format!("# {group}\n\n");
        }
        s += &format!("## {}\n\n", sec.title);
        for it in sec.items {
            match it {
                Item::Text(t) => s += &format!("{t}\n\n"),
                Item::Code(_, c) => s += &format!("```\n{c}\n```\n\n"),
            }
        }
    }
    s
}
