---
name: overfit-nuget-consolidate
description: Answer a "consolidate your NuGet packages" prompt in a repository that uses Central Package Management — check what the tool is actually complaining about before changing a version, because under CPM the classic per-project version drift cannot happen and the warning almost always means something else. Reports drift, stale pins, packages outside central management, and projects the solution does not build. Read-only on versions; it never edits a pin.
model: sonnet
color: purple
---

# "Consolidate your packages" under Central Package Management

Visual Studio and `dotnet list package` both offer to consolidate versions. In a repository where
every version is already pinned in one file, that prompt is either about something the solution does not
contain, or about a package that escaped central management. Find out which before touching a version.

## Why the classic answer is the wrong one here

Consolidation, classically, means "three projects reference the same package at three versions; pick one".
**Central Package Management makes that state unreachable inside the solution**: a project names the package
and the version comes from `Directory.Packages.props`. So a consolidation prompt is evidence about
something else, and acting on it as if it were version drift edits a pin for no reason.

| Problem | Symptom | Consequence |
|---|---|---|
| Package outside central management | `PackageReference` carries its own `Version=` | That project's version drifts silently; the central file is no longer the whole truth |
| `VersionOverride` on a project | Central pin bypassed for one project | Real drift, deliberate or forgotten — the file's history says which |
| Project outside the solution | The IDE sees it, `dotnet build Overfit.sln` never does | Nothing in CI covers it; its packages are audited by nobody |
| Stale pin | `PackageVersion` for a package no reference uses | Carries an advisory surface for a dependency that is not shipped |
| Template / sample project | Inline versions that look like violations | Deliberate: a `dotnet new` template ships standalone and must pin its own |

## When to Use

- A tool, an IDE or a reviewer asks for package consolidation
- Before a release, to confirm the central file is still the whole truth
- After adding a project, which is the moment one escapes both the solution and central management
- When a `NuGetAudit` finding names a package nobody can locate

## When Not to Use

- To decide **which version to move to** — that is `overfit-packages-update`, which reports what changed
  between two versions and how far to bump. This skill only asks whether the versions are centrally managed
- To bump anything. It reports; a human edits
- For transitive-dependency conflicts (`NU1605`, `NU1608`) — those are a restore problem, not a
  consolidation one, and the message names the two versions itself

## Inputs

| Input | Required | Description |
|---|---|---|
| The CPM switch | Yes | `ManagePackageVersionsCentrally`. **Read it where it is set, not where you expect it** |
| Central version file | Yes | `Directory.Packages.props` — every `PackageVersion` entry |
| Solution | Yes | Which projects the build actually covers |
| Every `.csproj` in the tree | Yes | Including ones the solution does not list — that is half the finding |

## Workflow

### Step 1: Find where CPM is switched on, and do not assume the file

In this repository the property lives in **`Directory.Build.props`**, not in `Directory.Packages.props`.
Looking only in the file named after the feature reports "CPM: off" and turns the whole analysis upside
down — measured, on the first run of this procedure.

### Step 2: List what the solution actually contains

Parse the `.sln`. A project in the tree is not necessarily a project in the build, and packages in one the
solution does not list are covered by no build, no audit and no CI job.

### Step 3: Compare three sets, not one

- **used**: every `PackageReference Include` across solution projects;
- **declared**: every `PackageVersion Include` in the central file;
- **escaped**: any `PackageReference` carrying `Version=` or `VersionOverride=`.

`used − declared` is a package outside central management. `declared − used` is a stale pin. `escaped` is
the only genuine version drift CPM permits.

### Step 4: Separate deliberate from accidental

A `dotnet new` template ships to somebody else's machine and **must** pin its own versions; it is neither in
the solution nor under this repository's central file, and reporting it as a violation is noise. A
production project outside the solution is the opposite: a real finding.

### Step 5: Report the direction; do not edit

Say which side should move and why. A stale pin and an escaped version have opposite fixes, and only the
repository's owner knows whether a project was left out of the solution on purpose.

## Validation

- [ ] The CPM switch was read from the file that actually sets it
- [ ] Every `.csproj` in the tree was scanned, not only the ones the solution lists
- [ ] Deliberate template pins are separated from accidental escapes
- [ ] Projects outside the solution are named, with what they reference
- [ ] Stale pins are listed as stale, not as candidates for a bump
- [ ] No version was edited

## Measured on this repository, re-measured 2026-08-11

Run so the next run has a baseline rather than a blank page. **Re-check the counts before quoting them** —
the 2026-08-10 baseline below went stale in three places within a day, and a stale "measured" line in a
skill is worse than no line, because the next run cites it as current fact.

- **26 projects in the solution, 31 packages, and zero missing a `PackageVersion` entry.** Central
  management is intact; there is nothing to consolidate inside the solution, and a prompt to do so is not
  about version drift. *(Was 25 on 2026-08-10.)*
- **No stale pins.** `TorchSharp-cpu = 0.106.0` was the one, declared and referenced by no project; it was
  removed on 2026-08-10 and `git grep -i torchsharp` now returns no `PackageVersion`.
- **`Sources/Server.AspNet` is now IN the solution** and its single `PackageReference`
  (`Microsoft.CodeAnalysis.BannedApiAnalyzers`) carries no inline version, so it is correctly under CPM.
  The 2026-08-10 entry saying the solution does not build it is no longer true.
- **Eight `.csproj` outside the solution, one of which has `PackageReference`s.**
  `Templates/content/OverfitChat` (3 packages, inline versions) is a `dotnet new` template and correct as
  it stands. The other seven — `Demo/{AndroidBenchApp,OverfitChatApp,SkillEvalConsole,VoiceClone,VoiceLoop}`,
  `Sources/AndroidBench`, `Templates/DevOnBike.Overfit.Templates` — carry only `ProjectReference`, so
  nothing escapes CPM through them. **They are still outside `NuGetAudit`'s reach**, because that gate runs
  on the solution build.

## Common Pitfalls

| Pitfall | Solution |
|---|---|
| Looking for the CPM switch in `Directory.Packages.props` | It is an MSBuild property and lives in `Directory.Build.props` here. Grep for it rather than guessing the file |
| Reporting template pins as violations | A template ships standalone. Check solution membership before calling an inline version a defect |
| Treating a stale pin as a bump candidate | `overfit-packages-update` would then research a package nothing uses. Delete or keep, do not upgrade |
| Editing a version to make the prompt go away | Under CPM the prompt is not usually about a version at all |
| Scanning only solution projects | The most interesting finding is the project the solution does not list |
| Confusing this with transitive conflicts | `NU1605`/`NU1608` are restore diagnostics and name their own versions; they are not consolidation |
