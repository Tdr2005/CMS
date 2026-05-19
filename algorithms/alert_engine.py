"""
Algorithm 5 – Alert Generation Engine
Exact multi-condition logic:
  WD  = Weapon Detected
  FD  = Face Detected
  Fl  = Face Label (Suspect | Law Enforcer | Unknown)
  ABD = Abnormal Behaviour / Violence Detected
  IPETO = Individuals Present Except Those Observed
Outputs: Danger | Caution | Warning | Observe
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger("AlertEngine")

# Alert level constants
DANGER  = "Danger"
CAUTION = "Caution"
WARNING = "Warning"
OBSERVE = "Observe"

# Colours for UI (hex)
ALERT_COLOURS = {
    DANGER:  "#FF1744",
    CAUTION: "#FF6D00",
    WARNING: "#FFD600",
    OBSERVE: "#00E676",
}


@dataclass
class AlertContext:
    """Input state for one evaluation cycle."""
    # Algorithm 5 variables
    WD:    bool = False    # Weapon Detected
    FD:    bool = False    # Face Detected
    Fl:    str  = ""       # "Suspect" | "Law Enforcer" | "Unknown" | ""
    ABD:   bool = False    # Abnormal Behaviour / Violence Detected
    IPETO: bool = False    # Individuals Present Except Those Observed

    # Extra metadata
    weapon_label:     str   = ""
    weapon_conf:      float = 0.0
    violence_conf:    float = 0.0
    recognized_name:  str   = ""
    recognized_id:    str   = ""
    face_count:       int   = 0
    frame_timestamp:  str   = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class AlertResult:
    """Output of one alert evaluation."""
    level:       str
    description: str
    colour:      str
    context:     AlertContext
    timestamp:   str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return {
            "level":           self.level,
            "description":     self.description,
            "colour":          self.colour,
            "timestamp":       self.timestamp,
            "wd":              self.context.WD,
            "fd":              self.context.FD,
            "fl":              self.context.Fl,
            "abd":             self.context.ABD,
            "ipeto":           self.context.IPETO,
            "weapon_label":    self.context.weapon_label,
            "weapon_conf":     self.context.weapon_conf,
            "violence_conf":   self.context.violence_conf,
            "recognized_name": self.context.recognized_name,
            "recognized_id":   self.context.recognized_id,
            "face_count":      self.context.face_count,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Algorithm 5 – Core Evaluation Logic
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_alert(ctx: AlertContext) -> AlertResult:
    """
    Algorithm 5 – Exact multi-condition logic tree:

    ┌─────────────────────────────────────────────────────────────────────┐
    │ DANGER  = (WD ∧ ABD ∧ FD ∧ Fl=Suspect)                            │
    │         ∨ (WD ∧ FD ∧ Fl=Suspect)                                   │
    │         ∨ (WD ∧ ABD ∧ IPETO)                                       │
    ├─────────────────────────────────────────────────────────────────────┤
    │ CAUTION = (ABD ∧ FD ∧ Fl=Suspect)                                  │
    │         ∨ (WD ∧ ABD ∧ ¬FD)                                         │
    │         ∨ (WD ∧ Fl=Unknown)                                         │
    │         ∨ (WD ∧ IPETO)                                              │
    ├─────────────────────────────────────────────────────────────────────┤
    │ WARNING = (FD ∧ Fl=Suspect ∧ ¬WD)                                  │
    │         ∨ (ABD ∧ IPETO ∧ ¬WD)                                      │
    │         ∨ (FD ∧ Fl=Unknown ∧ ABD)                                   │
    │         ∨ (IPETO ∧ ABD)                                             │
    ├─────────────────────────────────────────────────────────────────────┤
    │ OBSERVE = (Fl=Law Enforcer) — law is present                        │
    │         ∨ (FD ∧ Fl=Unknown ∧ ¬ABD ∧ ¬WD)                          │
    │         ∨ everything else                                            │
    └─────────────────────────────────────────────────────────────────────┘
    """

    WD    = ctx.WD
    FD    = ctx.FD
    Fl    = ctx.Fl
    ABD   = ctx.ABD
    IPETO = ctx.IPETO

    fl_suspect      = (Fl == "Suspect")
    fl_law_enforcer = (Fl == "Law Enforcer")
    fl_unknown      = (Fl == "Unknown")

    # ── DANGER ──────────────────────────────────────────────────────────────
    if WD and ABD and FD and fl_suspect:
        level = DANGER
        desc  = (f"CRITICAL: Armed suspect ({ctx.recognized_name or 'Unknown'}) detected "
                 f"with violent behaviour. Weapon: {ctx.weapon_label}.")
    elif WD and FD and fl_suspect:
        level = DANGER
        desc  = (f"CRITICAL: Known suspect ({ctx.recognized_name or 'Unknown'}) armed with "
                 f"{ctx.weapon_label}. Immediate response required.")
    elif WD and ABD and IPETO:
        level = DANGER
        desc  = (f"CRITICAL: Weapon detected with violence among unidentified crowd. "
                 f"Weapon: {ctx.weapon_label}.")

    # ── CAUTION ─────────────────────────────────────────────────────────────
    elif ABD and FD and fl_suspect:
        level = CAUTION
        desc  = (f"HIGH ALERT: Known suspect ({ctx.recognized_name or 'Unknown'}) exhibiting "
                 f"violent/abnormal behaviour.")
    elif WD and ABD and not FD:
        level = CAUTION
        desc  = (f"HIGH ALERT: Weapon ({ctx.weapon_label}) detected with violent activity. "
                 f"No face identified – perpetrator unknown.")
    elif WD and fl_unknown:
        level = CAUTION
        desc  = (f"HIGH ALERT: Weapon ({ctx.weapon_label}) held by unidentified individual.")
    elif WD and IPETO:
        level = CAUTION
        desc  = (f"HIGH ALERT: Weapon ({ctx.weapon_label}) detected in crowd of untracked individuals.")

    # ── WARNING ─────────────────────────────────────────────────────────────
    elif FD and fl_suspect and not WD:
        level = WARNING
        desc  = (f"WARNING: Known suspect ({ctx.recognized_name or 'Unknown'}) spotted – "
                 f"no weapon yet. Monitor closely.")
    elif ABD and IPETO and not WD:
        level = WARNING
        desc  = "WARNING: Abnormal/violent behaviour detected among unobserved individuals."
    elif FD and fl_unknown and ABD:
        level = WARNING
        desc  = "WARNING: Unidentified person exhibiting abnormal behaviour."
    elif IPETO and ABD:
        level = WARNING
        desc  = "WARNING: Abnormal crowd behaviour detected."

    # ── OBSERVE ─────────────────────────────────────────────────────────────
    elif fl_law_enforcer:
        level = OBSERVE
        desc  = (f"OBSERVE: Law Enforcer ({ctx.recognized_name}) present in frame. "
                 f"Situation under monitoring.")
    elif FD and fl_unknown and not ABD and not WD:
        level = OBSERVE
        desc  = "OBSERVE: Unidentified person in frame – no threat indicators."
    else:
        level = OBSERVE
        desc  = "OBSERVE: No significant threat indicators detected. Normal surveillance."

    colour = ALERT_COLOURS[level]
    result = AlertResult(level=level, description=desc, colour=colour, context=ctx)

    logger.info(f"[AlertEngine] → {level}: {desc[:80]}...")
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Context Builder  – translate raw detector outputs → AlertContext
# ──────────────────────────────────────────────────────────────────────────────

def build_alert_context(
    weapon_detections: list[dict],
    violence_result:   dict,
    face_results:      list[dict],
    known_person_threshold: int = 1,
) -> AlertContext:
    """
    Bridge between detector outputs and Algorithm 5 variables.
    """
    WD = len(weapon_detections) > 0
    FD = len(face_results) > 0
    ABD = violence_result.get("is_violent", False)

    # Determine Fl (face label)
    Fl = ""
    recognized_name = ""
    recognized_id   = ""
    suspect_found   = False
    law_found       = False

    for fr in face_results:
        if fr.get("recognized"):
            role = fr.get("role", "Unknown")
            if role == "Suspect":
                suspect_found = True
                recognized_name = fr.get("name", "")
                recognized_id   = fr.get("unique_id", "")
            elif role == "Law Enforcer":
                law_found = True
                recognized_name = fr.get("name", "")
                recognized_id   = fr.get("unique_id", "")

    if suspect_found:
        Fl = "Suspect"
    elif law_found:
        Fl = "Law Enforcer"
    elif FD:
        Fl = "Unknown"

    # IPETO: multiple unidentified faces > threshold
    unknown_faces = [f for f in face_results if not f.get("recognized")]
    IPETO = len(unknown_faces) >= known_person_threshold and not suspect_found and not law_found

    best_weapon = weapon_detections[0] if weapon_detections else {}

    return AlertContext(
        WD=WD,
        FD=FD,
        Fl=Fl,
        ABD=ABD,
        IPETO=IPETO,
        weapon_label=best_weapon.get("label", ""),
        weapon_conf=best_weapon.get("confidence", 0.0),
        violence_conf=violence_result.get("confidence", 0.0),
        recognized_name=recognized_name,
        recognized_id=recognized_id,
        face_count=len(face_results),
    )
