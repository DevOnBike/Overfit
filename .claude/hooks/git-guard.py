"""PreToolUse hook: allow read-only git and gh, plus commit and push to a NON-DEFAULT branch.

WHAT CHANGED ON 2026-12-30, AND WHAT DID NOT
    The user lifted the read-only boundary for two operations and two only: committing, and pushing to a
    branch that is not the default one. Everything else stays exactly as it was. The grant was given in
    their own typed message and the scope was chosen explicitly; nothing inferred it.

    STILL BLOCKED, deliberately, because they were not granted:
      - a push to main/master, and `--all` / `--mirror`, which include it;
      - force in any spelling (`-f`, `--force`, `--force-with-lease`), and `--delete`;
      - every history REWRITE: `--amend`, `rebase`, `reset --hard`, `filter-branch`;
      - every mutating `gh`: releases, workflow runs, PRs, issues.

    A push that rewrites or deletes is not "commit and push" and must not arrive as a side effect of it.
    Widening this is one edit per line above; narrowing it back is one `git checkout` of this file.

    The allowlist shape is UNCHANGED and is still the point. The two granted subcommands were added to an
    explicit allow set with a predicate each - they were not removed from a deny list. Every subcommand
    nobody has thought about stays blocked.

    NOTE FOR WHOEVER EDITS THIS FILE NEXT. This hook inspects the literal text of every Bash command, so a
    patch script that merely CONTAINS the granted subcommand names used to be refused by the hook it was
    patching. Edit this file with a non-Bash tool, or keep the names out of the shell payload.

WHY A HOOK AND NOT ONLY A DENY LIST
    `.claude/settings.json` denies ~120 git/gh forms by prefix match. Prefix matching cannot see through
    `git -C . commit`, `cd x && git commit`, `GIT_DIR=y git push` or `$(git tag -f v1)`. This parses the
    command instead: it splits on shell separators, strips environment prefixes and git's global options,
    finds the real subcommand, and checks it against an ALLOWLIST of read-only operations.

    An allowlist is the point. A deny list is wrong here by construction - every new mutating subcommand is
    permitted until somebody remembers to add it.

    Prefix matching also cannot see a BRANCH NAME, which is why the main/master limit lives here and not in
    settings.json: `Bash(git push *)` cannot tell `nazgul` from `main`.

FAILURE POLICY, and it is deliberate - REVISED 2026-08-13
    On an unexpected exception this hook fails OPEN for ordinary work and CLOSED for anything git-ish.

    The original policy allowed everything on an exception, so that one bug in this script could not block
    every Bash call and leave no way to work without editing settings by hand. That reasoning is right for
    `dotnet` and `python` and wrong for `git`: an exception while parsing means the parser is confused, and
    the commands most likely to confuse it are the unusual, nested or obfuscated forms - precisely the ones
    that must not be waved through. So the except handler now re-checks the RAW payload with the same
    fast-path pattern and BLOCKS when it mentions git or gh.

    The cost of that was close to zero when agents were read-only. It is no longer zero: a parser bug now
    also costs the two granted operations. The asymmetry still runs the same way - the old policy's failure
    mode was a silent repository mutation - so the policy stands, but a false block is now more expensive
    than it was, and one has already happened (see KNOWN FALSE POSITIVE).

    If stdin cannot be read at all, there is no evidence of a git command and the hook allows: the
    settings.json deny list, which stays in place, is the remaining layer.

KNOWN FALSE POSITIVE, measured 2026-12-30
    The fast path matches the WORD `git` anywhere in the command text, so a Python variable named `git`
    inside a heredoc was parsed as a git invocation and refused. That is the cry-wolf half of this
    repository's own guard rule, and it is recorded rather than fixed because the fix - parsing shell
    quoting well enough to know what is inside a heredoc - is more likely to open a hole than the symptom
    is to cost anything. Rename the variable.

Exit codes: 0 = allow, 2 = block (stderr is shown to Claude).
"""
import sys, json, re, shlex, os

# --- git subcommands that only read. Everything absent from this list is blocked.
GIT_READONLY = {
    "status", "diff", "log", "show", "describe", "blame", "shortlog", "grep",
    "rev-parse", "rev-list", "name-rev", "whatchanged", "cherry",
    "ls-files", "ls-tree", "ls-remote", "cat-file", "count-objects", "for-each-ref",
    "check-ignore", "check-attr", "verify-commit", "verify-tag", "var", "help", "version",
    "diff-tree", "diff-index", "diff-files", "merge-base", "range-diff", "difftool",
}
# Read-only only in certain forms; each has its own check below.
GIT_CONDITIONAL = {"branch", "config", "remote", "reflog", "symbolic-ref", "tag", "stash", "worktree", "notes", "bisect"}

# --- Branches that must never receive a push from an agent. The grant covers working branches only.
PROTECTED_BRANCHES = {"main", "master"}

# --- NOT read-only, and allowed on purpose since 2026-12-30; see the header. Each name here has a
# predicate in GIT_GRANTED_CHECKS, so membership is necessary and not sufficient.
GIT_GRANTED = {"commit", "push"}

# NOT read-only, but allowed on purpose: CLAUDE.md's contract is to finish at a "clean or STAGED" tree, so
# staging is part of the agreed end state. It destroys nothing — `git add` only moves content into the index.
# Delete this set if you decide staging is the user's alone; nothing else needs to change.
GIT_STAGING = {"add"}

# --- gh: "<command> <subcommand>" pairs that only read.
GH_READONLY = {
    ("run", "list"), ("run", "view"), ("run", "watch"), ("run", "download"),
    ("pr", "list"), ("pr", "view"), ("pr", "diff"), ("pr", "checks"), ("pr", "status"),
    ("issue", "list"), ("issue", "view"), ("issue", "status"),
    ("release", "list"), ("release", "view"),
    ("repo", "view"), ("repo", "list"),
    ("workflow", "list"), ("workflow", "view"),
    ("auth", "status"), ("browse", None), ("search", None),
    ("label", "list"), ("cache", "list"), ("secret", "list"), ("variable", "list"),
}

# The fast path, hoisted so the failure handler can reuse the SAME test the happy path uses — two
# different notions of "git-ish" would be a hole. `\.exe` is matched explicitly: an earlier version
# excluded any following '.', to avoid matching paths like `foo.git`, and `git.exe push` walked
# straight through it on Windows.
GIT_ISH = re.compile(r"(^|[^\w.-])(git|gh)(\.exe)?([^\w-]|$)", re.IGNORECASE)

BLOCK_MESSAGE = (
    "BLOCKED by .claude/hooks/git-guard.py: `{cmd}`\n"
    "Git and GitHub are read-only for agents here, EXCEPT committing and pushing to a branch that is not\n"
    "main/master. Force, --delete, --amend, rebase, reset --hard and every mutating `gh` stay blocked.\n"
    "Finish at a clean or staged working tree and report the exact command for the user to run themselves."
)


def split_segments(command: str):
    """Split a command line into the pieces a shell would run separately."""
    parts = re.split(r"&&|\|\||[;\n|]", command)
    out = []
    for p in parts:
        out.append(p)
        # Command substitutions run their own commands; check those too.
        for m in re.finditer(r"\$\(([^()]*)\)|`([^`]*)`", p):
            out.append(m.group(1) or m.group(2) or "")
    return [s.strip() for s in out if s and s.strip()]


def tokenize(segment: str):
    try:
        return shlex.split(segment, posix=True)
    except ValueError:
        return segment.split()


def strip_env_prefix(tokens):
    """Drop leading VAR=value assignments and shell noise so the real program is first."""
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", t) or t in ("env", "sudo", "command", "time", "nohup"):
            i += 1
            continue
        break
    return tokens[i:]


def git_subcommand(tokens):
    """Return the real subcommand, skipping git's global options (-C, -c, --git-dir=, ...)."""
    i = 1
    while i < len(tokens):
        t = tokens[i]
        if t in ("-C", "-c", "--exec-path", "--git-dir", "--work-tree", "--namespace"):
            i += 2
            continue
        if t.startswith("-"):
            i += 1
            continue
        return t, tokens[i + 1:]
    return None, []


def git_conditional_ok(sub, args):
    """Forms of otherwise-mutating subcommands that only read."""
    flat = " ".join(args)
    if sub == "branch":
        # Listing is fine; -d/-D/-m/-M/--delete/--move/--copy/--set-upstream are not.
        return not re.search(r"(^|\s)(-[dDmMcC]|--delete|--move|--copy|--set-upstream|--unset-upstream|--edit-description)(\s|$)", " " + flat)
    if sub == "config":
        return bool(re.search(r"(^|\s)(--get|--get-all|--get-regexp|--list|-l)(\s|$)", " " + flat))
    if sub == "remote":
        return not args or args[0] in ("-v", "--verbose", "show", "get-url")
    if sub == "reflog":
        return not args or args[0] == "show"
    if sub == "symbolic-ref":
        # Reading takes one ref; writing takes a ref AND a value.
        return len([a for a in args if not a.startswith("-")]) <= 1
    if sub in ("tag", "stash", "notes", "worktree"):
        return bool(args) and args[0] in ("list", "-l", "--list", "show")
    return False


def current_branch():
    """The checked-out branch, read from git itself. Returns None when it cannot be determined.

    Returning None is treated as PROTECTED by every caller: an unknown branch could be main, and the
    whole point of this function is to stop a push that nobody named reaching the default branch.
    """
    try:
        import subprocess
        r = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        name = r.stdout.strip()
        return name if r.returncode == 0 and name and name != "HEAD" else None
    except Exception:  # noqa: BLE001 - see the docstring: unknown means protected
        return None


def push_destinations(args):
    """Every branch this push would write to. An empty list means "the current branch"."""
    positional = [a for a in args if not a.startswith("-")]
    refspecs = positional[1:]           # positional[0] is the remote
    out = []
    for spec in refspecs:
        dest = spec.split(":")[-1]      # src:dst -> dst;  a plain name -> itself
        dest = dest.rsplit("/", 1)[-1]  # refs/heads/main -> main
        if dest:
            out.append(dest)
    return out


def git_commit_ok(args):
    """Plain commits only.

    --amend rewrites a commit that may already be pushed, and --no-verify skips the hooks the user
    installed. Neither is "commit"; both were outside the grant.
    """
    flat = " " + " ".join(args) + " "
    if re.search(r"\s(--amend|--no-verify|-n)\s", flat):
        return False, "committing with --amend or --no-verify rewrites history or skips the user's hooks"
    return True, ""


def git_push_ok(args):
    """A push that only ADDS commits, and only to a branch that is not the default one."""
    flat = " " + " ".join(args) + " "

    if re.search(r"\s(-f|--force|--force-with-lease|--force-if-includes)(=\S*)?\s", flat):
        return False, "pushing with force rewrites remote history"
    if re.search(r"\s(--delete|--mirror|--all|--prune)\s", flat):
        return False, "--delete/--mirror/--all/--prune deletes refs or includes every branch, main among them"

    targets = push_destinations(args)
    if not targets:
        branch = current_branch()
        if branch is None:
            return False, "no refspec was given and the current branch could not be determined"
        targets = [branch]

    resolved = []
    for t in targets:
        if t.upper() == "HEAD":
            branch = current_branch()
            if branch is None:
                return False, "the refspec is HEAD and the current branch could not be determined"
            resolved.append(branch)
        else:
            resolved.append(t)

    for t in resolved:
        if t.lower() in PROTECTED_BRANCHES:
            return False, f"the push targets the protected branch `{t}`"

    return True, ""


GIT_GRANTED_CHECKS = {"commit": git_commit_ok, "push": git_push_ok}


def check_git(tokens):
    sub, args = git_subcommand(tokens)
    if sub is None:
        return False, "bare `git` with no subcommand"
    if sub in GIT_READONLY or sub in GIT_STAGING:
        return True, ""
    if sub in GIT_CONDITIONAL:
        if git_conditional_ok(sub, args):
            return True, ""
        return False, f"`git {sub}` in a form that writes"
    if sub in GIT_GRANTED:
        return GIT_GRANTED_CHECKS[sub](args)
    return False, f"`git {sub}` is not a read-only subcommand"


def check_gh(tokens):
    args = [t for t in tokens[1:] if not t.startswith("-")]
    if not args:
        return False, "bare `gh`"
    cmd = args[0]
    sub = args[1] if len(args) > 1 else None

    if cmd == "api":
        # Default method is GET; anything else mutates.
        flat = " ".join(tokens)
        m = re.search(r"(?:-X|--method)\s+(\w+)", flat)
        if m and m.group(1).upper() != "GET":
            return False, f"`gh api` with method {m.group(1).upper()}"
        return True, ""

    if (cmd, sub) in GH_READONLY or (cmd, None) in GH_READONLY:
        return True, ""
    return False, f"`gh {cmd}{' ' + sub if sub else ''}` is not a read-only operation"


def main(raw):
    payload = json.loads(raw) if raw.strip() else {}
    command = (payload.get("tool_input") or {}).get("command", "") or ""

    # Fast path: nothing git-ish, nothing to do. Keeps the blast radius tiny.
    if not GIT_ISH.search(command):
        return 0

    for segment in split_segments(command):
        tokens = strip_env_prefix(tokenize(segment))
        if not tokens:
            continue
        program = os.path.basename(tokens[0]).lower()
        program = program[:-4] if program.endswith(".exe") else program

        if program == "git":
            ok, why = check_git(tokens)
        elif program == "gh":
            ok, why = check_gh(tokens)
        else:
            continue

        if not ok:
            sys.stderr.write(BLOCK_MESSAGE.format(cmd=segment.strip()) + f"\nReason: {why}\n")
            return 2

    return 0


if __name__ == "__main__":
    # Read OUTSIDE main so the failure handler still has the payload to judge. Previously `raw` was local
    # to main, so an exception in json.loads destroyed the only evidence of what was being run.
    try:
        RAW = sys.stdin.read()
    except Exception:  # noqa: BLE001 — no payload means no evidence of a git command; see failure policy
        RAW = ""

    try:
        sys.exit(main(RAW))
    except Exception as exc:  # noqa: BLE001 — see the failure policy at the top of this file
        if GIT_ISH.search(RAW):
            sys.stderr.write(
                "BLOCKED by .claude/hooks/git-guard.py: the guard itself failed while parsing a command "
                f"that mentions git or gh, so it is refusing rather than guessing.\nReason: {exc}\n"
                "Run the command yourself if it is meant to happen; fix this hook if it is not.\n")
            sys.exit(2)

        sys.stderr.write(f"git-guard hook error (allowing, settings.json deny list still applies): {exc}\n")
        sys.exit(0)
