//! Setup and usage instructions for connecting an AI assistant (shown in the app's assistant
//! window with copy buttons; `omp/README.md` carries the same text).

use super::tools::tool_defs;

pub enum Item {
    Text(String),
    /// a block of text to copy: (label, content)
    Code(String, String),
}

pub struct Section {
    pub title: String,
    pub items: Vec<Item>,
}

/// Where `omp-mcp` is: next to the running executable when it is there, else the bare name.
pub fn mcp_exe() -> String {
    let name = if cfg!(windows) { "omp-mcp.exe" } else { "omp-mcp" };
    if let Ok(me) = std::env::current_exe() {
        let p = me.with_file_name(name);
        if p.exists() {
            return p.display().to_string();
        }
    }
    name.to_string()
}

fn text(s: &str) -> Item {
    Item::Text(s.to_string())
}

fn code(label: &str, s: impl Into<String>) -> Item {
    Item::Code(label.to_string(), s.into())
}

fn json_config(exe: &str) -> String {
    let e = serde_json::to_string(exe).unwrap_or_else(|_| "\"omp-mcp\"".into());
    format!("{{\n  \"mcpServers\": {{\n    \"openmultiphysics\": {{\n      \"command\": {e},\n      \"args\": []\n    }}\n  }}\n}}")
}

pub fn sections(exe: &str) -> Vec<Section> {
    let quoted = if exe.contains(' ') { format!("\"{exe}\"") } else { exe.to_string() };
    let tools = tool_defs().iter().map(|d| format!("{}: {}", d.name, d.description.split(". ").next().unwrap_or("").trim_end_matches('.'))).collect::<Vec<_>>().join("\n");
    vec![
        Section {
            title: "How it works".into(),
            items: vec![
                text("OpenMultiPhysics works with AI assistants in two ways. Both use the same tools: search the component library, add and wire components, set attributes, choose the study, validate, run it and read compact results."),
                text("1. Built-in assistant (this window): pick a provider on the Settings tab (Anthropic or OpenAI with an API key, a local server such as Ollama / LM Studio, or a signed-in agent over ACP: Claude Code, Codex or Gemini CLI running on the account you are logged in with, no key needed), then chat on the Chat tab. The assistant edits the model you have open; every change can be undone with Ctrl/Cmd+Z."),
                text("2. MCP server (omp-mcp): Claude Desktop, Claude Code, Cursor and any other MCP client launch the omp-mcp program and use the same tools. With the app running and \"Let MCP clients connect\" on (Settings tab), they edit the open model live, so you watch the model map change, and every change can be undone in the app. Without the app they work on an in-memory model (open_model / save_model move it to and from files)."),
            ],
        },
        Section {
            title: "Claude Code".into(),
            items: vec![
                text("Add the server once (user scope makes it available in every project), then check it with /mcp inside Claude Code:"),
                code("terminal", format!("claude mcp add --scope user openmultiphysics -- {quoted}")),
            ],
        },
        Section {
            title: "Claude Desktop".into(),
            items: vec![
                text("Open Settings > Developer > Edit Config (the file is claude_desktop_config.json: ~/Library/Application Support/Claude/ on macOS, %APPDATA%\\Claude\\ on Windows), add the server, and restart Claude Desktop:"),
                code("claude_desktop_config.json", json_config(exe)),
            ],
        },
        Section {
            title: "Cursor".into(),
            items: vec![
                text("Add the server to ~/.cursor/mcp.json (all projects) or .cursor/mcp.json (one project), or use Settings > MCP > Add new server:"),
                code("mcp.json", json_config(exe)),
            ],
        },
        Section {
            title: "Other MCP clients".into(),
            items: vec![
                text("Any client that starts MCP servers over stdio works: transport stdio (JSON-RPC 2.0, one message per line), command below, no arguments needed."),
                code("command", quoted.clone()),
                text("Protocol revisions 2025-11-25, 2025-06-18, 2025-03-26 and 2024-11-05 are served; the server answers initialize, tools/list, tools/call and ping, and ignores other notifications. A client that sends notifications/cancelled stops a running study."),
            ],
        },
        Section {
            title: "Connecting to the running app".into(),
            items: vec![
                text("omp-mcp looks for the app on every tool call, so the order of starting does not matter. The app listens on 127.0.0.1 only (default port 27879, the next free one when taken) and every request must carry a token the app writes, readable by your user only, to the folder below when it starts."),
                code("discovery files", format!("{}\n  current.port, token", super::config::control_dir().display())),
                text("Options of omp-mcp: --headless never connect (in-memory model only); --connect PORT use that port (the token is still read from the token file or OMP_MCP_TOKEN); environment OMP_MCP_PORT / OMP_MCP_TOKEN; OMP_CONFIG_DIR moves the settings and discovery folder. The endpoint can be switched off on the Settings tab."),
                text("When no app answers, tool results begin with a note saying the model is an in-memory one. When the app starts, the next call switches to its open model (also with a note)."),
            ],
        },
        Section {
            title: "Example prompts".into(),
            items: vec![
                code("", "Load the slider-crank example, run it, and tell me the piston's maximum velocity."),
                code("", "Build a mass on a spring with a damper: 2 kg, k = 5000 N/m, c = 20 Ns/m, released from 0.1 m. Run 2 s and report the oscillation frequency."),
                code("", "Create a parametric study of the spring-mass model: k = 2000, 5000 and 10000 N/m as three cases, run them and compare the peak displacement."),
                code("", "Find the first five natural frequencies of a 1 m steel cantilever beam, 20 mm square cross-section (modal study)."),
                code("", "Check my model for errors and explain what is wrong with each one."),
                code("", "Add a sinusoidal force of 50 N at 8 Hz to the tip of the beam and run a frequency sweep from 1 to 100 Hz."),
            ],
        },
        Section { title: "Tools".into(), items: vec![text("Every tool works on the model in the app (or the in-memory model) and returns compact text."), code("", tools)] },
    ]
}

/// The sections as plain text (for logs and the README generator).
pub fn plain(exe: &str) -> String {
    let mut s = String::new();
    for sec in sections(exe) {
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
