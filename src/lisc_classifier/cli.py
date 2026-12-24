"""The `lisc` command: one entry point, one sub-command per tool."""
import sys
from importlib import import_module

# command -> (module, function that takes the argument list, one-line help)
COMMANDS = {
    "ingest-parse": ("lisc_classifier.ingest.parse_saved", "cli_main", "read saved-page HTML files into posts"),
    "ingest-merge": ("lisc_classifier.ingest.merge_export", "cli_main", "join the LinkedIn export to the parsed posts"),
    "keyphrases": ("lisc_classifier.keyphrases", "main", "discover: extract key phrases"),
    "embeddings": ("lisc_classifier.embeddings", "main", "discover: embed the posts"),
    "cluster": ("lisc_classifier.cluster", "main", "discover: cluster the posts"),
    "taxonomy-draft": ("lisc_classifier.taxonomy_draft", "main", "discover: draft a taxonomy"),
    "taxonomy-freeze": ("lisc_classifier.taxonomy_freeze", "main", "discover: validate and freeze the taxonomy"),
    "classify": ("lisc_classifier.classify_run", "main", "classify posts with a local model"),
    "load": ("lisc_classifier.store", "main", "load results into the SQLite library"),
    "dashboard": ("lisc_classifier.dashboard_launch", "main", "open the dashboard in your browser"),
    "export": ("lisc_classifier.export", "main", "write CSV / JSON files"),
    "sample": ("lisc_classifier.sample", "main", "copy the invented sample files to try the tool"),
    "check-ollama": ("lisc_classifier.check_ollama", "main", "test that Ollama answers"),
}


def _usage():
    lines = ["usage: lisc <command> [options]   (lisc <command> --help for options)", "", "commands:"]
    lines += [f"  {name:<16} {text}" for name, (_, _, text) in COMMANDS.items()]
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(_usage())
        return 0
    name, rest = argv[0], argv[1:]
    if name not in COMMANDS:
        print(f"lisc: unknown command '{name}'\n\n{_usage()}", file=sys.stderr)
        return 2
    module_name, func_name, _ = COMMANDS[name]
    func = getattr(import_module(module_name), func_name)   # imported only now, so `lisc --help` needs no heavy packages
    return func(rest) or 0


if __name__ == "__main__":
    sys.exit(main())
