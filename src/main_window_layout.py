"""
Menu and panel layout of the main window.

The features add their menu items where they are set up; _organize_menus
then arranges the View, Data and Review menus into groups (moving the
existing actions, so their shortcuts and handlers are unchanged). Any action
not named here is kept, at the end of its menu.

The default panel layout (also what View → Panels → Reset Panel Layout
restores) shows the panels used all the time; Keypoints and Image
Adjustments open when needed.
"""
import logging

from PySide6.QtWidgets import QMenu

log = logging.getLogger(__name__)

SEP = "-"

# Menu title -> entries: action text, SEP, or (submenu title, [entries])
MENU_LAYOUT = {
    "View": [
        "Fit in View", "Reset Zoom", "Zoom In", "Zoom Out", SEP,
        "Minimap", "Crosshair", "Show Previous Image Faintly (Onion Skin)", "Go To", SEP,
        ("Panels", ["Images", "Image Tags", "Classes", "Annotations", "Properties", "YOLO", "SAM3",
                    "Keypoints", "Image Adjustments", SEP, "Reset Panel Layout"]), SEP,
        "Dark Mode",
    ],
    "Data": [
        ("Auto-Label", ["Batch Auto-Label...", "Retrain && Propose...", "Suggest Image Tags with a Classifier..."]),
        ("Train", ["Train YOLO...", "Training Studio..."]),
        ("Explore", ["Dataset Statistics...", "Plot Labeled Images...", "Find Similar Images / Near-Duplicates..."]),
        SEP,
        "Data Generation...",
    ],
    "Review": [
        "Accept Proposals && Next", "Reject Proposals && Next", "Toggle Image Reviewed",
        "Accept All Proposals in Project...", SEP,
        "Check Labels...", "Find Label Errors with a Model...", SEP,
        ("Team", ["Assign Images to Annotators...", "Next Image Assigned to Me", "Compare Annotators..."]),
    ],
}
# Menus whose actions move elsewhere and that then disappear
MERGED_MENUS = {"Plot": "Data"}

# Panels hidden in the default layout (they open when their tool or menu item is used)
HIDDEN_BY_DEFAULT = ("_keypoint_dock", "_adjust_dock")


def _title(menu: QMenu) -> str:
    return menu.title().replace("&&", "\0").replace("&", "").replace("\0", "&")


def _key(text: str) -> str:
    """Action texts compare without mnemonics; '&&' in the layout means a literal '&'."""
    return text.replace("&&", "\0").replace("&", "").replace("\0", "&")


class LayoutMixin:
    def _organize_menus(self):
        bar = self.menuBar()
        menus = {_title(a.menu()): (a, a.menu()) for a in bar.actions() if a.menu()}
        for name, entries in MENU_LAYOUT.items():
            if name not in menus:
                continue
            _, menu = menus[name]
            pool = {}
            for source in [name] + [m for m, target in MERGED_MENUS.items() if target == name]:
                if source in menus:
                    for act in menus[source][1].actions():
                        if not act.isSeparator():
                            pool.setdefault(_key(act.text()), act)
            leftovers = [a for a in menu.actions() if not a.isSeparator()]
            # Detach (not clear(): that deletes the actions the menu owns)
            for act in list(menu.actions()):
                menu.removeAction(act)
            used = set()
            self._fill_menu(menu, entries, pool, used)
            extra = [a for a in leftovers if id(a) not in used]
            for source, target in MERGED_MENUS.items():
                if target == name and source in menus:
                    extra += [a for a in menus[source][1].actions() if not a.isSeparator() and id(a) not in used]
            if extra:
                menu.addSeparator()
                for act in extra:
                    menu.addAction(act)
                log.debug("Menu %s: kept unlisted actions %s", name, [a.text() for a in extra])
        for source in MERGED_MENUS:
            if source in menus:
                bar.removeAction(menus[source][0])

    def _fill_menu(self, menu: QMenu, entries, pool, used):
        for entry in entries:
            if entry == SEP:
                if menu.actions() and not menu.actions()[-1].isSeparator():
                    menu.addSeparator()
            elif isinstance(entry, tuple):
                title, children = entry
                sub = menu.addMenu(title)
                self._fill_menu(sub, children, pool, used)
                if not sub.actions():
                    menu.removeAction(sub.menuAction())
            elif entry == "Reset Panel Layout":
                act = menu.addAction("Reset Panel Layout")
                act.setToolTip("Put every panel back where it starts")
                act.triggered.connect(self._reset_panel_layout)
            else:
                act = pool.get(_key(entry))
                if act is not None:
                    if act.menu() is not None:
                        menu.addMenu(act.menu())
                    else:
                        menu.addAction(act)
                    used.add(id(act))

    # -- panels ----------------------------------------------------------------------------
    def _capture_default_layout(self):
        """Call after the panels are set up and before the saved layout is restored."""
        for attr in HIDDEN_BY_DEFAULT:
            dock = getattr(self, attr, None)
            if dock is not None:
                dock.hide()
        self._annotation_dock.raise_()
        self._images_dock.raise_()
        self._default_window_state = self.saveState()

    def _reset_panel_layout(self):
        state = getattr(self, "_default_window_state", None)
        if state is not None:
            self.restoreState(state)
            self.statusBar().showMessage("Panels reset to the default layout.", 3000)
