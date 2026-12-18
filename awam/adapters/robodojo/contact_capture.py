"""Kit startup observer: enable force reporting before PhysX creates scene bodies.

Only the PhysxContactReportAPI and its reporting threshold are authored. No
mass, material, solver, collision filtering, transforms or task state is changed.
"""

from pathlib import Path
import os

_registration = None
_callback = None
_busy = False


def install():
    global _registration, _callback
    if _registration is not None:
        return
    from pxr import Usd, Tf, UsdPhysics, PhysxSchema
    from awam.adapters.robodojo.collision_contact_audit import ensure_contact_report
    from awam.contracts.common import append_jsonl

    def changed(notice, stage):
        global _busy
        if _busy or stage is None:
            return
        _busy = True
        try:
            paths = {
                *notice.GetResyncedPaths(),
                *(p for p in notice.GetChangedInfoOnlyPaths() if p.IsPrimPath()),
            }
            for path in paths:
                prim = stage.GetPrimAtPath(path.GetPrimPath())
                if not prim or not str(prim.GetPath()).startswith("/World"):
                    continue
                for body in Usd.PrimRange(prim):
                    if body.HasAPI(UsdPhysics.RigidBodyAPI):
                        ensure_contact_report(body, PhysxSchema.PhysxContactReportAPI)
        except Exception as error:
            append_jsonl(
                Path(os.environ["AWAM_GT_AUDIT_ROOT"]) / "contact_capture_errors.jsonl",
                dict(error=type(error).__name__ + ": " + str(error)),
            )
        finally:
            _busy = False

    _callback = changed  # Tf stores a weak callback; retain it for the whole app.
    _registration = Tf.Notice.RegisterGlobally(Usd.Notice.ObjectsChanged, _callback)
    append_jsonl(
        Path(os.environ["AWAM_GT_AUDIT_ROOT"]) / "contact_capture_startup.jsonl",
        dict(
            pid=os.getpid(),
            schema="physx-contact-report-observer/v1",
            changes=["PhysxContactReportAPI", "physxContactReport:threshold=0"],
            physics_and_scoring_changes=False,
        ),
    )


if __name__ == "__main__":
    from awam.adapters.robodojo.contact_capture import install

    install()
