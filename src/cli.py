"""
Command-line batch mode (no window):

    python main.py plot   --images DIR [--labels DIR] [--classes FILE] [--out DIR] [--csv FILE] ...
    python main.py check  PROJECT.json
    python main.py stats  PROJECT.json
    python main.py studio [--workspace DIR]                 Training Studio window on its own
    python main.py studio-jobs list|run|cancel|resume ...   Training Studio job queue without a window
    python main.py reset-settings [--yes]                   Forget window layout, recent files, SAM paths...

Run `python main.py <command> --help` for all options.
"""
import argparse
import sys
from pathlib import Path

from .io.image_io import image_size

COMMANDS = ("plot", "check", "stats", "studio", "studio-jobs", "reset-settings")


def _load_entries(images_dir: str, labels_dir, classes_file):
    """(image path, width, height, annotations) for every image in the folder."""
    from .io import label_plotter as lp

    names = lp.read_class_names(classes_file) if classes_file else None
    labelmaps = {}
    for path in lp.list_images(images_dir):
        label = lp.find_label(path, labels_dir)
        width, height = image_size(path)  # Header only, EXIF orientation applied
        annotations = []
        if label:
            class_names = names
            if class_names is None:
                folder = str(Path(label).parent)
                if folder not in labelmaps:
                    labelmaps[folder] = lp.find_class_names(label)
                class_names = labelmaps[folder]
            annotations = lp.load_annotations(label, width, height, class_names)
        yield path, width, height, label, annotations


def cmd_plot(args) -> int:
    from .io import label_plotter as lp
    from .io.image_transform import read_image

    if not args.out and not args.csv:
        print("Nothing to do: give --out (annotated images) and/or --csv (measurements).", file=sys.stderr)
        return 2
    if args.out and Path(args.out).resolve() == Path(args.images).resolve():
        print("--out must not be the images folder (the originals would be overwritten).", file=sys.stderr)
        return 2

    style = lp.PlotStyle(thickness=args.thickness, fill_opacity=args.opacity,
                         show_labels=not args.no_labels, show_dimensions=not args.no_dims,
                         dimension_mode=args.dims, mm_per_pixel=args.mm_per_px)
    rows, saved, unlabeled = [], 0, 0
    entries = list(_load_entries(args.images, args.labels, args.classes))
    if not entries:
        print(f"No images found in {args.images}", file=sys.stderr)
        return 1
    for i, (path, width, height, label, annotations) in enumerate(entries, 1):
        name = Path(path).name
        if label is None:
            unlabeled += 1
        need_pixels = args.out or (args.csv and args.appearance and annotations)
        image = read_image(path) if need_pixels else None
        if args.out:
            if image is None:
                print(f"  ! could not read {name}", file=sys.stderr)
                continue
            out_name = name if args.format == "same" else Path(name).stem + args.format
            if lp.save_image(lp.render(image, annotations, style), str(Path(args.out) / out_name)):
                saved += 1
        if args.csv:
            rows += lp.measure(name, annotations, width, height, mm_per_pixel=args.mm_per_px,
                               image_bgr=image if args.appearance else None)
        print(f"\r  {i}/{len(entries)} {name[:60]:<60}", end="", flush=True)
    print()

    if args.csv:
        lp.write_measurements_csv(args.csv, rows, lp.columns(args.mm_per_px, args.appearance))
        print(f"Measurements: {len(rows)} object(s) -> {args.csv}")
    if args.out:
        print(f"Annotated images: {saved} -> {args.out}")
    if unlabeled:
        print(f"{unlabeled} image(s) had no label file")
    return 0


def _load_project(path: str):
    from .io.project_io import ProjectIO
    project = ProjectIO.load_from_file(path)
    if project is None:
        print(f"Could not load project: {path}", file=sys.stderr)
    return project


def cmd_check(args) -> int:
    from .io.label_checks import CheckSettings, run_checks
    project = _load_project(args.project)
    if project is None:
        return 1
    issues = run_checks(project, CheckSettings(min_area=args.min_area, duplicate_iou=args.duplicate_iou,
                                               rare_class_count=args.rare))
    for issue in issues:
        where = issue.image_name or "(project)"
        print(f"{issue.severity:7}  {issue.kind:22}  {where:40}  {issue.message}")
    errors = sum(i.severity == "error" for i in issues)
    print(f"\n{len(issues)} issue(s), {errors} error(s)")
    return 1 if errors else 0


def cmd_stats(args) -> int:
    from .io.dataset_stats import compute
    project = _load_project(args.project)
    if project is None:
        return 1
    s = compute(project)
    print(f"Images: {s.images}  labelled: {s.labelled_images}  reviewed: {s.reviewed_images}")
    print(f"Objects: {s.objects}  unreviewed proposals: {s.proposals}")
    print("Per class:")
    for name, n in s.per_class.items():
        areas = s.areas_per_class.get(name, [])
        median = sorted(areas)[len(areas) // 2] if areas else 0
        print(f"  {name:30} {n:7}   median area {median:,.0f} px²")
    print("Per type: " + ", ".join(f"{k} {v}" for k, v in s.per_type.items()))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="main.py", description="Image Annotator batch mode")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plot", help="Draw labels on images and/or export measurements")
    p.add_argument("--images", required=True, help="Folder of images")
    p.add_argument("--labels", help="Labels folder (default: next to images, ../labels, labels/)")
    p.add_argument("--classes", help="Class names file, one per line (default: labelmap.txt/classes.txt nearby)")
    p.add_argument("--out", help="Folder for annotated images")
    p.add_argument("--csv", help="Measurements CSV")
    p.add_argument("--format", default="same", choices=["same", ".png", ".jpg"], help="Annotated image format")
    p.add_argument("--mm-per-px", type=float, default=0.0, help="Scale for mm columns and labels")
    p.add_argument("--dims", default="axis", choices=["axis", "object"],
                   help="Size lines along the image axes or along the object")
    p.add_argument("--appearance", action="store_true", help="Add colour and texture columns to the CSV")
    p.add_argument("--thickness", type=int, default=0, help="Outline width in px (0 = automatic)")
    p.add_argument("--opacity", type=float, default=0.25, help="Fill opacity 0-1")
    p.add_argument("--no-labels", action="store_true", help="Don't draw class names")
    p.add_argument("--no-dims", action="store_true", help="Don't draw size lines")
    p.set_defaults(func=cmd_plot)

    c = sub.add_parser("check", help="List label problems in a project (exit code 1 if errors)")
    c.add_argument("project", help="Project .json")
    c.add_argument("--min-area", type=float, default=25.0)
    c.add_argument("--duplicate-iou", type=float, default=0.9)
    c.add_argument("--rare", type=int, default=10)
    c.set_defaults(func=cmd_check)

    s = sub.add_parser("stats", help="Dataset statistics of a project")
    s.add_argument("project", help="Project .json")
    s.set_defaults(func=cmd_stats)

    st = sub.add_parser("studio", help="Open the Training Studio window on its own")
    st.add_argument("--workspace", help="Workspace folder (default: ANNOTATOR_STUDIO_HOME or ~/ImageAnnotatorStudio)")
    st.set_defaults(func=cmd_studio)

    sj = sub.add_parser("studio-jobs", help="Training Studio job queue without a window")
    sj.add_argument("action", choices=("list", "run", "cancel", "resume"),
                    help="list jobs | run the queue until it is empty | cancel JOB | resume EXPERIMENT")
    sj.add_argument("target", nargs="?", help="job id (cancel) or experiment id (resume)")
    sj.add_argument("--workspace", help="Workspace folder")
    sj.add_argument("--force", action="store_true", help="cancel: kill the worker instead of a graceful stop")
    sj.add_argument("--device", help="resume: device to use (default: the previous one)")
    sj.set_defaults(func=cmd_studio_jobs)

    rs = sub.add_parser("reset-settings",
                        help="Forget the app's saved settings (window layout, recent projects, SAM/YOLO paths)")
    rs.add_argument("--yes", action="store_true", help="Don't ask for confirmation")
    rs.set_defaults(func=cmd_reset_settings)
    return parser


def cmd_reset_settings(args) -> int:
    """Clear the QSettings store the app keeps between sessions. Projects are not touched."""
    from PySide6.QtCore import QSettings
    settings = QSettings("ImageAnnotator", "ImageAnnotator")
    if not args.yes:
        answer = input(f"Clear all saved settings in {settings.fileName()}? Projects are not affected. [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("Nothing changed.")
            return 1
    settings.clear()
    settings.sync()
    print("Settings cleared.")
    return 0


def _workspace(path):
    from .studio import Workspace, default_workspace_dir
    return Workspace(path or default_workspace_dir())


def cmd_studio(args) -> int:
    from .app import setup_application
    from .widgets.studio import StudioWindow
    app = setup_application()
    win = StudioWindow(workspace_dir=str(_workspace(args.workspace).root))
    win.show()
    return app.exec()


def cmd_studio_jobs(args) -> int:
    import time
    from .studio.jobs.manager import JobManager, ACTIVE
    mgr = JobManager(_workspace(args.workspace))
    if args.action == "list":
        mgr.reconcile()
        for j in mgr.list(limit=50):
            print(f"{j['id']}  {j['kind']:<9} {j['status']:<11} {j['device']:<5} "
                  f"{100 * (j.get('progress') or 0):5.1f}%  {j.get('message') or ''}")
        return 0
    if args.action == "cancel":
        if not args.target:
            print("cancel needs a job id", file=sys.stderr)
            return 2
        print(mgr.cancel(args.target, force=args.force))
        return 0
    if args.action == "resume":
        if not args.target:
            print("resume needs an experiment id", file=sys.stderr)
            return 2
        job = mgr.resume(args.target, device=args.device)
        print(f"queued {job['id']}")
    # run: start queued jobs as capacity allows until nothing is queued or running
    while True:
        mgr.tick()
        active = mgr.list(list(ACTIVE))
        if not active:
            break
        line = " | ".join(f"{j['kind']} {j['id'][-6:]} {j['status']} {100 * (j.get('progress') or 0):.0f}% "
                          f"{j.get('message') or ''}" for j in active)
        print(line[:200], flush=True)
        time.sleep(5)
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
