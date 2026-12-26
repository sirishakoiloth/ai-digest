"""Command line.

    python -m ai_digest profile            build your interest profile from Gmail (runs locally)
    python -m ai_digest run --dry-run      fetch and rank, print instead of emailing
    python -m ai_digest run                fetch, rank, email
    python -m ai_digest label              mark past candidates as worth reading or not
    python -m ai_digest eval               precision@5: agent and rerank picks vs. prefilter alone
"""

import argparse
import json

from ai_digest import evals, runner


def main() -> None:
    ap = argparse.ArgumentParser(prog="ai_digest")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("profile", help="build interest profile from Gmail")
    p.add_argument("--limit", type=int, default=250, help="max emails to read")
    p.add_argument("--query", default=None, help="Gmail search query")

    r = sub.add_parser("run", help="build and send today's digest")
    r.add_argument("--dry-run", action="store_true", help="print the digest instead of emailing it")
    r.add_argument("--not-before", type=int, default=None, metavar="HOUR", help="exit if it's earlier than this local hour (for cron)")
    r.add_argument("--force", action="store_true", help="send even if today's digest already went out")
    r.add_argument("-n", type=int, default=5)

    lab = sub.add_parser("label", help="label past candidates")
    lab.add_argument("--limit", type=int, default=50)
    sub.add_parser("eval", help="score picks against your labels")

    args = ap.parse_args()
    if args.cmd == "profile":
        from ai_digest import gmail
        from ai_digest.llm import LLM
        from ai_digest.profile import build_profile, load_interests, save_profile

        exclude = load_interests().get("exclude_senders", [])
        signals = gmail.fetch_signals(args.query or gmail.DEFAULT_QUERY, args.limit, exclude)
        llm = LLM()
        profile = build_profile(llm, signals)
        save_profile(profile)
        print(json.dumps(profile, indent=2))
        print(f"\nBuilt from {len(signals)} emails. {llm.usage()}")
        print("Saved to state/profile.json. Upload it for the scheduled job with:\n"
              "  gh secret set PROFILE_JSON < state/profile.json")
    elif args.cmd == "run":
        log = runner.run(dry_run=args.dry_run, not_before=args.not_before, force=args.force, n=args.n)
        if log:
            print(f"\n{log['fresh']} fresh items, {len(log['picks'])} picks, "
                  f"{len(log['source_errors'])} source errors, fallback={log['fallback']}, llm={log['llm']}")
    elif args.cmd == "label":
        evals.label(args.limit)
    elif args.cmd == "eval":
        print(json.dumps(evals.evaluate(), indent=2))


if __name__ == "__main__":
    main()
