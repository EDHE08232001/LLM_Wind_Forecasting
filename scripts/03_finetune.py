"""Fine-tune Chronos-2 with LoRA (default) or QLoRA, then score the best adapter on the test months."""

from _common import base_arg_parser, load_config

from windfc.chronos import METHODS, VARIANTS
from windfc.pipeline import ensure_processed, stage_evaluate_saved, stage_finetune


def main() -> None:
    parser = base_arg_parser(__doc__)
    parser.add_argument("--method", choices=METHODS, default=None, help="default: finetune.method in the config")
    parser.add_argument("--variants", nargs="+", default=None, choices=VARIANTS,
                        help="default: finetune.variants in the config")
    parser.add_argument("--no-grid", action="store_true",
                        help="train only the first context length and learning rate of the grid")
    parser.add_argument("--eval-only", nargs="*", default=None, metavar="ADAPTER_DIR",
                        help="skip training; score the given adapter directories (or the best saved ones)")
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    ensure_processed(cfg)
    if args.eval_only is not None:
        stage_evaluate_saved(cfg, args.eval_only)
    else:
        stage_finetune(cfg, method=args.method, variants=args.variants, grid=not args.no_grid)


if __name__ == "__main__":
    main()
