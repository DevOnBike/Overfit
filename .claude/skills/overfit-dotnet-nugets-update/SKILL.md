---
name: overfit-dotnet-nugets-update
description: Claude Code skill for checking and updating NuGet packages in a .NET 10 solution using native CLI commands.
model: sonnet
color: purple
---

# .NET 10 NuGet Updates

Use this skill when the user asks to check, list, update, upgrade, or audit NuGet package dependencies in a .NET 10 repository.

## When to Use

- Before a release, on a dependency-refresh branch, or when a security advisory lands
- When `NuGetAudit` promotes `NU1901`-`NU1904` to errors and the build stops

## When Not to Use

- To take a bump without checking what changed between the two versions. A version number is not a changelog
- For a per-package verdict with reasoning — dispatch the `overfit-packages-update` agent, which reports
  what changed and how far to bump, and never edits a version itself
- On a prerelease pin without a decision. `OpenTelemetry.Exporter.Prometheus.AspNetCore` is pinned
  deliberately and fires `OVERFITPRERELEASE` on purpose (`XC-6`, open)

## Inputs

| Input | Required | Description |
|---|---|---|
| `Directory.Packages.props` | Yes | Central package management — every version lives here, not in the csproj |
| Target framework | Yes | .NET 10 |
| Risk appetite | Yes | Take now / take with a measurement / take with a build check / pinned on purpose |

## Instructions

1. **Find the Solution:** Locate the `.sln` file in the current repository. If there are multiple, ask the user which one to use.
2. **Check for Updates:** Run `dotnet package list --outdated --format json --output-version 1` against the solution. 
   * *Note: If the user specifically asks to check for security vulnerabilities, use `--vulnerable` instead of `--outdated`.*
3. **Report:** Parse the output and show the user a clean, readable table of packages that have available updates (Current Version vs Latest Version).
4. **No Updates?** If everything is up to date, simply reply in green text: `no updates needed` and exit.
5. **Ask for Confirmation:** If updates are found, **YOU MUST ASK** the user if they want to proceed with the updates. Do not run any update commands without explicit consent.
6. **Update:** Once confirmed, use the native .NET 10 command: `dotnet package update --project <path-to-project>` for each project in the solution that needs updates.
7. **Verify:** After updating, run `dotnet restore`, followed by `dotnet build`, and inform the user if the build succeeded.

## Rules
- Strictly use the .NET CLI (`dotnet package list` / `dotnet package update`). Do not manually edit XML `.csproj` files unless CLI fails.
- Default to stable package versions unless the user explicitly asks for prerelease.

## Workflow

1. Read `Directory.Packages.props` — every version lives there under central package management.
2. Query the newest available version per package with the .NET CLI, not from memory.
3. For each difference, read **what changed** between the pinned and the newest version.
4. Classify: take now / take with a measurement / take with a build check / pinned on purpose.
5. Report the table. Do not edit a version as part of the survey.

## Validation

- [ ] Every pinned package was checked, and packages not checked are named
- [ ] Each proposed bump cites what changed, not just the version numbers
- [ ] Deliberate pins were recognised as deliberate rather than reported as stale
- [ ] `NuGetAudit` findings (`NU1901`–`NU1904`) are separated from ordinary version drift
- [ ] A bump that could move performance is marked as needing a measurement

## Common Pitfalls

| Pitfall | Solution |
|---|---|
| Bumping because a newer version exists | A version number is not a changelog. Read the diff or say you did not |
| Editing versions during a survey | The survey reports; the human decides and applies |
| Treating a prerelease pin as an oversight | `OpenTelemetry.Exporter.Prometheus.AspNetCore` is pinned deliberately and fires `OVERFITPRERELEASE` on purpose (`XC-6`) |
| Editing a `.csproj` version | Central package management — versions live in `Directory.Packages.props` only |
| Assuming a green build means a safe bump | A bump that changes timing needs a measurement, not a compile |
