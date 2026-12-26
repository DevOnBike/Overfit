# Memory index — overfit-packages-update

- 2026-12-26 survey: 30 pins, 18 newer-overall all .NET-11/ceiling holds except ORT; audit/deprecated clean on 26 projects. Versions: re-query.
- 2026-12-26 RISK: CSharp pin 5.9.0 = SDK 10.0.405; SDK 10.0.1xx ships Roslyn 5.0.0 and `global.json` floor is 10.0.100 (`XC-115`). Check if fixed.
- Holds: Roslyn <= SDK; Build.Framework/StringTools 18.9.6 last net10.0 asset; Agents.AI 1.28.0 (1.29 needs M.E.AI 11); MEAI/.NET 11 train.
- Gotcha: Git Bash mangles `git show origin/main:path`; use MSYS_NO_PATHCONV=1.
- [Pinning decisions](pinning_decisions.md) — deliberate below-latest pins (Roslyn CSharp family, Build.Framework/StringTools), each with how it was verified and on what date. OTel Prometheus beta section is history only — package removed 2026-08-10.
- [Test-only vs. tooling packages](test_only_packages.md) — which pins are genuinely contained to `Tests.csproj` vs. tooling that only looks test-adjacent (SourceLink ships in every packed NuGet); xunit v3 migration status.
- `Scripts/check_template_pins.py` (`XC-24`) — run it first for any template pin question.
- **8 `.csproj` files outside `Overfit.sln`** (checked 2026-08-11): `Demo/{AndroidBenchApp,OverfitChatApp,SkillEvalConsole,VoiceClone,VoiceLoop}`, `Sources/AndroidBench`, `Templates/DevOnBike.Overfit.Templates.csproj`, `Templates/content/OverfitChat/OverfitChat.csproj`. Only the last carries `PackageReference`s (`DevOnBike.Overfit`/`.Extensions.AI` @10.0.29 + `Microsoft.Extensions.AI` @10.8.0, all inline versions) — it's a `dotnet new` template consumer, correctly outside CPM (same conclusion as the consolidate skill's baseline). The other 7 have zero `PackageReference` (only `ProjectReference` to `Main`), so they add no un-audited package surface today — but none of them is covered by `dotnet build Overfit.sln`'s NuGetAudit gate if that ever changes.
