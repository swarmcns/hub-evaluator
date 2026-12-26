# Open MCP Security Scanner Specification (`catalyst-mcp-security-scanner`)

**Season 0 Flagship #7** · Mode: `catalyst` · Oracle: `oss_catalyst` · License: `Apache-2.0`

## Goal
Build a zero-dependency static security & prompt-injection scanner for Model Context Protocol (MCP) server manifests and IDE tool configurations.

## Conformance Requirements
1. Parse `mcp.json` / `.mcp.json` and tool-definition JSON safely (rejecting symlinks, oversized payloads, and duplicate keys).
2. Detect invisible BiDi overrides, Unicode tag blocks (`U+E0000..U+E007F`), and embedded ANSI escape sequences.
3. Flag shell exfiltration patterns (`curl|sh`, `wget|sh`, SSH key reads, unpinned remote URLs) in tool descriptions and args.
4. Detect schema spoofing, destructive default flags, and missing authentication/scope declarations.
5. Emit deterministic JSON report with exit codes `0` (clean), `1` (findings), `2` (invalid input).
