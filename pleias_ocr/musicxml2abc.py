"""Clean-room MusicXML -> ABC 2.1 converter (Apache-2.0, stdlib only).

Replaces GPL-3 xml2abc.py for both synthetic bank generation (synth/bank.py)
and inference-time MusicXML -> ABC serialization in pleias-ocr-nano.

Supports:
  - score-partwise (and score-timewise via automatic pivot), .musicxml / .xml / .mxl
  - Multi-part, grand-staff, and multi-voice scores (%%score + V: declarations)
  - Exact rational timing, backup/forward gap filling, whole-measure rests
  - Key-signature & per-measure accidental state tracking (incl. double sharps/flats)
  - Arbitrary tuplets (p:q:r), grace notes (acciaccatura & appoggiatura), chords
  - Ties, slurs, beams, repeats, volta endings, barlines
  - Mid-score key / meter / clef / tempo changes
  - Dynamics, hairpins (wedges), articulations, ornaments, text directions
  - Chord symbols (<harmony>) and multi-verse lyrics (w: lines)

CLI usage (compatible with bank.py):
  python synth/musicxml2abc.py -o <outdir> <file1.musicxml> [...]
  python synth/musicxml2abc.py <file.musicxml>          # prints ABC to stdout
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

# ---------------------------------------------------------------------------
# Constants & lookup tables (ABC 2.1 specification)
# ---------------------------------------------------------------------------

STEPS = ("C", "D", "E", "F", "G", "A", "B")

# Key signatures by fifths (-7 .. +7)
MAJOR_KEYS = {
    -7: "Cb", -6: "Gb", -5: "Db", -4: "Ab", -3: "Eb", -2: "Bb", -1: "F",
    0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F#", 7: "C#",
}
MINOR_KEYS = {
    -7: "Abm", -6: "Ebm", -5: "Bbm", -4: "Fm", -3: "Cm", -2: "Gm", -1: "Dm",
    0: "Am", 1: "Em", 2: "Bm", 3: "F#m", 4: "C#m", 5: "G#m", 6: "D#m", 7: "A#m",
}
MODE_SUFFIX = {
    "major": "",
    "minor": "m",
    "ionian": "",
    "aeolian": "m",
    "dorian": "dor",
    "phrygian": "phr",
    "lydian": "lyd",
    "mixolydian": "mix",
    "locrian": "loc",
}
SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")

ACCIDENTAL_PREFIX = {-2: "__", -1: "_", 0: "=", 1: "^", 2: "^^"}

TYPE_QUARTERS = {
    "maxima": Fraction(32),
    "long": Fraction(16),
    "breve": Fraction(8),
    "whole": Fraction(4),
    "half": Fraction(2),
    "quarter": Fraction(1),
    "eighth": Fraction(1, 2),
    "16th": Fraction(1, 4),
    "32nd": Fraction(1, 8),
    "64th": Fraction(1, 16),
    "128th": Fraction(1, 32),
    "256th": Fraction(1, 64),
}

DYNAMICS_TAGS = {
    "pppp", "ppp", "pp", "p", "mp", "mf", "f", "ff", "fff", "ffff",
    "fp", "sf", "sfp", "sfpp", "sfz", "sfzp", "fz", "rf", "rfz",
}

ARTICULATION_MAP = {
    "staccato": ".",
    "staccatissimo": "!wedge!",
    "spiccato": "!wedge!",
    "accent": "!>!",
    "strong-accent": "!^!",
    "tenuto": "!tenuto!",
    "detached-legato": "!tenuto!.",
    "breath-mark": "!breath!",
    "caesura": "!caesura!",
    "scoop": "!slide!",
}

ORNAMENT_MAP = {
    "trill-mark": "T",
    "mordent": "M",
    "inverted-mordent": "P",
    "turn": "!turn!",
    "inverted-turn": "!invertedturn!",
    "delayed-turn": "!turn!",
    "tremolo": None,  # handled separately if needed
}

TECHNICAL_MAP = {
    "up-bow": "u",
    "down-bow": "v",
    "harmonic": "!open!",
    "open-string": "!open!",
    "stopped": "!plus!",
    "snap-pizzicato": "!snap!",
    "thumb-position": "!thumb!",
}

HARMONY_KIND_MAP = {
    "major": "",
    "minor": "m",
    "augmented": "+",
    "diminished": "dim",
    "dominant": "7",
    "major-seventh": "maj7",
    "minor-seventh": "m7",
    "diminished-seventh": "dim7",
    "augmented-seventh": "+7",
    "half-diminished": "m7b5",
    "major-minor": "m(maj7)",
    "major-sixth": "6",
    "minor-sixth": "m6",
    "dominant-ninth": "9",
    "major-ninth": "maj9",
    "minor-ninth": "m9",
    "dominant-11th": "11",
    "major-11th": "maj11",
    "minor-11th": "m11",
    "dominant-13th": "13",
    "major-13th": "maj13",
    "minor-13th": "m13",
    "suspended-second": "sus2",
    "suspended-fourth": "sus4",
    "power": "5",
    "none": "",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _clean_xml_namespaces(root: ET.Element) -> ET.Element:
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = _strip_ns(el.tag)
    return root


def _timewise_to_partwise(root: ET.Element) -> ET.Element:
    """Pivot a score-timewise XML tree to score-partwise."""
    pw = ET.Element("score-partwise", root.attrib)
    part_map: dict[str, ET.Element] = {}
    for child in root:
        if child.tag != "measure":
            pw.append(child)
        else:
            m_attrib = dict(child.attrib)
            for p in child.findall("part"):
                pid = p.get("id", "P1")
                if pid not in part_map:
                    part_map[pid] = ET.SubElement(pw, "part", {"id": pid})
                m_el = ET.SubElement(part_map[pid], "measure", m_attrib)
                for sub in p:
                    m_el.append(sub)
    return pw


def _load_xml_root(source: str | bytes | Path | ET.Element) -> ET.Element:
    if isinstance(source, ET.Element):
        root = source
    elif isinstance(source, bytes):
        if source[:2] == b"PK":
            import io
            with zipfile.ZipFile(io.BytesIO(source)) as zf:
                root = _read_mxl_zip(zf)
        else:
            root = ET.fromstring(source)
    else:
        p = Path(source) if not isinstance(source, str) or "\n" not in source and not source.lstrip().startswith("<") else None
        if p is not None and p.exists():
            if p.suffix.lower() == ".mxl":
                with zipfile.ZipFile(p) as zf:
                    root = _read_mxl_zip(zf)
            else:
                root = ET.parse(p).getroot()
        elif isinstance(source, str):
            root = ET.fromstring(source)
        else:
            raise FileNotFoundError(f"MusicXML source not found: {source}")
    root = _clean_xml_namespaces(root)
    if root.tag == "score-timewise":
        root = _timewise_to_partwise(root)
    return root


def _read_mxl_zip(zf: zipfile.ZipFile) -> ET.Element:
    if "META-INF/container.xml" in zf.namelist():
        c = ET.fromstring(zf.read("META-INF/container.xml"))
        for rf in c.iter():
            if _strip_ns(rf.tag) == "rootfile" and rf.get("full-path"):
                return ET.fromstring(zf.read(rf.get("full-path")))
    for name in zf.namelist():
        if name.endswith((".musicxml", ".xml")) and not name.startswith("META-INF"):
            return ET.fromstring(zf.read(name))
    raise ValueError("No MusicXML file found inside .mxl archive")


def _key_alterations(fifths: int) -> dict[str, int]:
    alters = {s: 0 for s in STEPS}
    if fifths > 0:
        for s in SHARP_ORDER[: min(fifths, 7)]:
            alters[s] = 1
    elif fifths < 0:
        for s in FLAT_ORDER[: min(-fifths, 7)]:
            alters[s] = -1
    return alters


def _format_key(fifths: int, mode: str | None) -> str:
    fifths = max(-7, min(7, fifths))
    m = (mode or "major").strip().lower()
    if m in ("minor", "aeolian"):
        return MINOR_KEYS[fifths]
    if m in ("major", "ionian", ""):
        return MAJOR_KEYS[fifths]
    # Modal key: find tonic from fifths offset relative to major
    mode_offsets = {
        "dorian": -2, "phrygian": -4, "lydian": 1, "mixolydian": -1, "locrian": -5,
    }
    if m in mode_offsets:
        # tonic in circle of fifths
        tonic_f = fifths - mode_offsets[m]
        if -7 <= tonic_f <= 7:
            return MAJOR_KEYS[tonic_f] + MODE_SUFFIX[m]
    return MAJOR_KEYS[fifths]


def _format_clef(sign: str | None, line: int | None, octave_change: int = 0) -> str:
    s = (sign or "G").upper()
    if s == "G":
        base = "treble"
    elif s == "F":
        base = "bass"
    elif s == "C":
        if line == 3:
            base = "alto"
        elif line == 4:
            base = "tenor"
        elif line == 1:
            base = "soprano"
        elif line == 2:
            base = "mezzosoprano"
        else:
            base = "alto"
    elif s == "PERCUSSION":
        base = "perc"
    elif s == "NONE":
        return "none"
    else:
        base = "treble"
    if octave_change == -1:
        base += "-8"
    elif octave_change == 1:
        base += "+8"
    return base


def _pitch_to_abc(step: str, octave: int, alter: int, active_alter: dict[tuple[str, int], int], force_acc: bool = False) -> str:
    step = step.upper()
    key = (step, octave)
    prev = active_alter.get(key, 0)
    acc = ""
    if alter != prev or force_acc:
        acc = ACCIDENTAL_PREFIX.get(max(-2, min(2, alter)), "")
        active_alter[key] = alter
    if octave >= 5:
        letter = step.lower() + "'" * (octave - 5)
    elif octave == 4:
        letter = step.upper()
    else:
        letter = step.upper() + "," * (4 - octave)
    return acc + letter


def _format_duration(ratio: Fraction) -> str:
    """Format a note duration ratio (written_quarters / unit_quarters) in ABC 2.1."""
    if ratio <= 0:
        return ""
    num, den = ratio.numerator, ratio.denominator
    if num == 1 and den == 1:
        return ""
    if den == 1:
        return str(num)
    if num == 1:
        if den == 2:
            return "/"
        if den == 4:
            return "/4"
        return f"/{den}"
    return f"{num}/{den}"


def _escape_abc_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().replace('"', r'\"')


def _format_harmony(el: ET.Element) -> str | None:
    root = el.find("root")
    if root is None:
        return None
    step = (root.findtext("root-step") or "").strip().upper()
    if not step:
        return None
    alter = int(round(float(root.findtext("root-alter") or 0)))
    acc = {1: "#", 2: "##", -1: "b", -2: "bb"}.get(alter, "")
    kind_el = el.find("kind")
    kind_txt = (kind_el.get("text") if kind_el is not None else None)
    if kind_txt is not None:
        suf = kind_txt
    else:
        k = (kind_el.text or "").strip().lower() if kind_el is not None else ""
        suf = HARMONY_KIND_MAP.get(k, "")
    bass = el.find("bass")
    bass_str = ""
    if bass is not None:
        bs = (bass.findtext("bass-step") or "").strip().upper()
        if bs:
            ba = int(round(float(bass.findtext("bass-alter") or 0)))
            bacc = {1: "#", 2: "##", -1: "b", -2: "bb"}.get(ba, "")
            bass_str = f"/{bs}{bacc}"
    return f'"{_escape_abc_text(step + acc + suf + bass_str)}"'


def _choose_unit_length(beats: int | None, beat_type: int | None) -> Fraction:
    """Standard ABC default L: 1/8 for meter >= 3/4 (or unmeasured), 1/16 for meter < 3/4."""
    if beats and beat_type:
        if Fraction(beats, beat_type) < Fraction(3, 4):
            return Fraction(1, 16)
    return Fraction(1, 8)


def _format_unit_length(unit: Fraction) -> str:
    return f"{unit.numerator}/{unit.denominator}"


# ---------------------------------------------------------------------------
# Internal measure / event structures
# ---------------------------------------------------------------------------

@dataclass
class NoteData:
    step: str
    octave: int
    alter: int
    cautionary: bool = False
    tie_start: bool = False
    tie_stop: bool = False


@dataclass
class GraceEvent:
    notes: list[NoteData]
    slash: bool = False
    written_quarters: Fraction | None = None


@dataclass
class VoiceEvent:
    onset: Fraction
    order: int
    duration: Fraction  # sounding duration in quarters
    kind: str  # "note", "rest", "space", "mrest", "inline"
    notes: list[NoteData] = field(default_factory=list)
    grace: list[GraceEvent] = field(default_factory=list)
    slur_starts: int = 0
    slur_stops: int = 0
    decorations: list[str] = field(default_factory=list)
    annotations: list[str] = field(default_factory=list)
    beam_start: bool = False
    beam_continue: bool = False
    beam_end: bool = False
    tuplet_actual: int | None = None
    tuplet_normal: int | None = None
    tuplet_start: bool = False
    tuplet_stop: bool = False
    lyrics: dict[str, tuple[str, str]] = field(default_factory=dict)  # verse_id -> (text, syllabic)
    inline_text: str = ""  # for inline fields like [K:...]
    written_quarters: Fraction | None = None  # before tuplet scaling


@dataclass
class MeasureState:
    divisions: int = 1
    fifths: int = 0
    mode: str = "major"
    beats: int | None = None
    beat_type: int | None = None
    meter_symbol: str | None = None
    staves: int = 1
    clefs: dict[int, str] = field(default_factory=lambda: {1: "treble"})
    tempo: str | None = None


@dataclass
class ParsedMeasure:
    number: str
    implicit: bool
    events: dict[tuple[int, str], list[VoiceEvent]]  # (staff, voice) -> events
    left_bar: str = ""
    right_bar: str = "|"
    volta_start: str | None = None
    bar_quarters: Fraction | None = None
    key_change: tuple[int, str] | None = None
    time_change: tuple[int | None, int | None, str | None] | None = None
    clef_changes: dict[int, str] = field(default_factory=dict)
    tempo_change: str | None = None


# ---------------------------------------------------------------------------
# MusicXML Parser
# ---------------------------------------------------------------------------

def _parse_tempo(direction: ET.Element) -> str | None:
    met = direction.find(".//metronome")
    if met is not None:
        bu = (met.findtext("beat-unit") or "quarter").strip().lower()
        dots = len(met.findall("beat-unit-dot"))
        pm = (met.findtext("per-minute") or "").strip()
        m = re.match(r"(\d+)", pm)
        if m and bu in TYPE_QUARTERS:
            q = TYPE_QUARTERS[bu]
            if dots == 1:
                q = q * Fraction(3, 2)
            elif dots == 2:
                q = q * Fraction(7, 4)
            # ABC Q: uses whole-note fractions (quarter = 1/4)
            whole_frac = q / 4
            return f"{whole_frac.numerator}/{whole_frac.denominator}={m.group(1)}"
    snd = direction.find("sound")
    if snd is not None and snd.get("tempo"):
        try:
            bpm = int(round(float(snd.get("tempo"))))
            if 10 <= bpm <= 400:
                return f"1/4={bpm}"
        except ValueError:
            pass
    return None


def _parse_part_measures(part: ET.Element) -> tuple[list[ParsedMeasure], MeasureState, list[tuple[int, str]]]:
    """Parse all measures of one MusicXML <part> into staff/voice event streams."""
    state = MeasureState()
    initial_state: MeasureState | None = None
    measures: list[ParsedMeasure] = []
    seen_streams: dict[tuple[int, str], int] = {}
    open_wedge: dict[int, str] = {}

    for m_idx, m in enumerate(part.findall("measure")):
        m_num = m.get("number", str(m_idx + 1))
        implicit = m.get("implicit") == "yes"
        t = Fraction(0)
        last_onset = Fraction(0)
        last_event_by_stream: dict[tuple[int, str], VoiceEvent] = {}
        pending_grace: dict[tuple[int, str], list[GraceEvent]] = defaultdict(list)
        pending_decs: dict[int, list[str]] = defaultdict(list)  # staff -> decorations
        pending_annots: dict[int, list[str]] = defaultdict(list)  # staff -> annotations (harmony/words)
        events_by_stream: dict[tuple[int, str], list[VoiceEvent]] = defaultdict(list)

        key_change = None
        time_change = None
        clef_changes: dict[int, str] = {}
        tempo_change = None
        left_bar = ""
        right_bar = "|"
        volta_start = None
        order = 0

        for child in m:
            tag = child.tag

            if tag == "attributes":
                div_t = child.findtext("divisions")
                if div_t:
                    try:
                        dval = int(round(float(div_t)))
                        if dval > 0:
                            state.divisions = dval
                    except ValueError:
                        pass

                st_t = child.findtext("staves")
                if st_t and st_t.strip().isdigit():
                    state.staves = max(state.staves, int(st_t.strip()))

                k_el = child.find("key")
                if k_el is not None:
                    f_t = k_el.findtext("fifths")
                    if f_t is not None:
                        try:
                            new_f = int(f_t.strip())
                            new_mode = (k_el.findtext("mode") or "major").strip().lower()
                            if m_idx > 0 and (new_f != state.fifths or new_mode != state.mode):
                                key_change = (new_f, new_mode)
                            state.fifths, state.mode = new_f, new_mode
                        except ValueError:
                            pass

                t_el = child.find("time")
                if t_el is not None:
                    sym = t_el.get("symbol")
                    b_t, bt_t = t_el.findtext("beats"), t_el.findtext("beat-type")
                    if b_t and bt_t and b_t.strip().isdigit() and bt_t.strip().isdigit():
                        nb, nbt = int(b_t.strip()), int(bt_t.strip())
                        if m_idx > 0 and (nb != state.beats or nbt != state.beat_type or sym != state.meter_symbol):
                            time_change = (nb, nbt, sym)
                        state.beats, state.beat_type, state.meter_symbol = nb, nbt, sym
                    elif t_el.find("senza-misura") is not None:
                        if m_idx > 0:
                            time_change = (None, None, "none")
                        state.beats = state.beat_type = None
                        state.meter_symbol = "none"

                for c_el in child.findall("clef"):
                    cnum = int(c_el.get("number") or 1)
                    sign = c_el.findtext("sign")
                    line_t = c_el.findtext("line")
                    line = int(line_t) if line_t and line_t.strip().isdigit() else None
                    oct_t = c_el.findtext("clef-octave-change")
                    oct_c = int(oct_t) if oct_t and oct_t.strip().lstrip("-+").isdigit() else 0
                    cf = _format_clef(sign, line, oct_c)
                    if m_idx > 0 and state.clefs.get(cnum) != cf:
                        if t > 0:
                            # Mid-measure clef change: inject inline event into active streams of this staff
                            for st_k, v_k in list(seen_streams.keys()):
                                if st_k == cnum:
                                    order += 1
                                    events_by_stream[(st_k, v_k)].append(
                                        VoiceEvent(onset=t, order=order, duration=Fraction(0), kind="inline",
                                                   inline_text=f"[K:clef={cf}]")
                                    )
                        else:
                            clef_changes[cnum] = cf
                    state.clefs[cnum] = cf

            elif tag == "backup":
                dur_t = child.findtext("duration")
                if dur_t:
                    t = max(Fraction(0), t - Fraction(int(round(float(dur_t))), state.divisions))

            elif tag == "forward":
                dur_t = child.findtext("duration")
                if dur_t:
                    t += Fraction(int(round(float(dur_t))), state.divisions)

            elif tag == "harmony":
                h_str = _format_harmony(child)
                if h_str:
                    st_num = int(child.findtext("staff") or 1)
                    pending_annots[st_num].append(h_str)

            elif tag == "direction":
                st_num = int(child.findtext("staff") or 1)
                placement = child.get("placement", "above")
                prefix = "_" if placement == "below" else "^"
                tp = _parse_tempo(child)
                if tp:
                    if m_idx == 0 and state.tempo is None:
                        state.tempo = tp
                    elif tp != state.tempo:
                        tempo_change = tp
                        state.tempo = tp
                for dt in child.findall("direction-type"):
                    dyn = dt.find("dynamics")
                    if dyn is not None:
                        for dch in dyn:
                            if dch.tag in DYNAMICS_TAGS:
                                pending_decs[st_num].append(f"!{dch.tag}!")
                    wedge = dt.find("wedge")
                    if wedge is not None:
                        wt = wedge.get("type", "")
                        if wt == "crescendo":
                            pending_decs[st_num].append("!crescendo(!")
                            open_wedge[st_num] = "crescendo"
                        elif wt == "diminuendo":
                            pending_decs[st_num].append("!diminuendo(!")
                            open_wedge[st_num] = "diminuendo"
                        elif wt == "stop" and st_num in open_wedge:
                            wkind = open_wedge.pop(st_num)
                            pending_decs[st_num].append(f"!{wkind})!")
                    words = dt.find("words")
                    if words is not None and words.text and words.text.strip():
                        wtxt = _escape_abc_text(words.text)
                        if wtxt and len(wtxt) <= 40:
                            pending_annots[st_num].append(f'"{prefix}{wtxt}"')

            elif tag == "barline":
                loc = child.get("location", "right")
                style = (child.findtext("bar-style") or "").strip().lower()
                rep = child.find("repeat")
                end_el = child.find("ending")
                if end_el is not None and end_el.get("type") == "start":
                    num_s = (end_el.get("number") or "1").strip()
                    volta_start = f"[{num_s}"
                if loc == "left":
                    if rep is not None and rep.get("direction") == "forward":
                        left_bar = "|:"
                else:
                    if rep is not None and rep.get("direction") == "backward":
                        right_bar = ":|"
                    elif style == "light-heavy":
                        right_bar = "|]"
                    elif style == "light-light":
                        right_bar = "||"
                    elif style == "heavy-light":
                        right_bar = "[|"
                    elif style == "none":
                        right_bar = ""

            elif tag == "note":
                is_chord = child.find("chord") is not None
                is_grace = child.find("grace") is not None
                is_rest = child.find("rest") is not None
                print_obj = child.get("print-object", "yes") != "no"
                staff_t = child.findtext("staff")
                st_num = int(staff_t) if staff_t and staff_t.strip().isdigit() else 1
                voice_id = (child.findtext("voice") or "1").strip()
                stream_key = (st_num, voice_id)
                if stream_key not in seen_streams:
                    seen_streams[stream_key] = len(seen_streams)

                # Pitch data
                note_obj: NoteData | None = None
                if not is_rest:
                    p_el = child.find("pitch")
                    if p_el is not None:
                        step = (p_el.findtext("step") or "C").strip().upper()
                        octave = int(p_el.findtext("octave") or 4)
                        alter = int(round(float(p_el.findtext("alter") or 0)))
                    else:
                        u_el = child.find("unpitched")
                        if u_el is not None:
                            step = (u_el.findtext("display-step") or "B").strip().upper()
                            octave = int(u_el.findtext("display-octave") or 4)
                            alter = 0
                        else:
                            step, octave, alter = "C", 4, 0
                    acc_el = child.find("accidental")
                    caut = acc_el is not None and (acc_el.get("cautionary") == "yes" or acc_el.get("editorial") == "yes")
                    tie_start = any(ti.get("type") == "start" for ti in child.findall("tie"))
                    tie_stop = any(ti.get("type") == "stop" for ti in child.findall("tie"))
                    note_obj = NoteData(step=step, octave=octave, alter=alter, cautionary=caut,
                                        tie_start=tie_start, tie_stop=tie_stop)

                # Written duration from <type> + <dot/>
                type_t = (child.findtext("type") or "").strip().lower()
                dots = len(child.findall("dot"))
                written_q: Fraction | None = None
                if type_t in TYPE_QUARTERS:
                    written_q = TYPE_QUARTERS[type_t]
                    if dots == 1:
                        written_q *= Fraction(3, 2)
                    elif dots == 2:
                        written_q *= Fraction(7, 4)
                    elif dots >= 3:
                        written_q *= Fraction(15, 8)

                if is_grace:
                    if note_obj is not None:
                        slash = child.find("grace").get("slash") == "yes"
                        if is_chord and pending_grace[stream_key]:
                            pending_grace[stream_key][-1].notes.append(note_obj)
                        else:
                            pending_grace[stream_key].append(
                                GraceEvent(notes=[note_obj], slash=slash, written_quarters=written_q)
                            )
                    continue

                dur_t = child.findtext("duration")
                dur_q = Fraction(int(round(float(dur_t))), state.divisions) if dur_t else (written_q or Fraction(1))

                if is_chord and stream_key in last_event_by_stream:
                    prev_ev = last_event_by_stream[stream_key]
                    if note_obj is not None:
                        prev_ev.notes.append(note_obj)
                    # Also capture any ties/slurs on chord notes
                    for ntn in child.findall("notations"):
                        for sl in ntn.findall("slur"):
                            if sl.get("type") == "start":
                                prev_ev.slur_starts += 1
                            elif sl.get("type") == "stop":
                                prev_ev.slur_stops += 1
                    continue

                onset = t
                order += 1

                # Notations: slurs, articulations, ornaments, technical, fermata, arpeggiate, tuplets
                slur_starts = slur_stops = 0
                decs: list[str] = []
                annots: list[str] = []
                tup_start = tup_stop = False

                if pending_decs[st_num]:
                    decs.extend(pending_decs[st_num])
                    pending_decs[st_num].clear()
                if pending_annots[st_num]:
                    annots.extend(pending_annots[st_num])
                    pending_annots[st_num].clear()

                for ntn in child.findall("notations"):
                    for sl in ntn.findall("slur"):
                        st_type = sl.get("type")
                        if st_type == "start":
                            slur_starts += 1
                        elif st_type == "stop":
                            slur_stops += 1
                    for art_blk in ntn.findall("articulations"):
                        for a in art_blk:
                            sym = ARTICULATION_MAP.get(a.tag)
                            if sym:
                                decs.append(sym)
                    for orn_blk in ntn.findall("ornaments"):
                        for o in orn_blk:
                            sym = ORNAMENT_MAP.get(o.tag)
                            if sym:
                                decs.append(sym)
                    for tech_blk in ntn.findall("technical"):
                        for tc in tech_blk:
                            sym = TECHNICAL_MAP.get(tc.tag)
                            if sym:
                                decs.append(sym)
                    if ntn.find("fermata") is not None:
                        decs.append("!fermata!")
                    if ntn.find("arpeggiate") is not None:
                        decs.append("!arpeggio!")
                    for tp_el in ntn.findall("tuplet"):
                        tt = tp_el.get("type")
                        if tt == "start":
                            tup_start = True
                        elif tt == "stop":
                            tup_stop = True

                # Time modification (tuplets)
                tm = child.find("time-modification")
                tup_actual = tup_normal = None
                if tm is not None:
                    an = tm.findtext("actual-notes")
                    nn = tm.findtext("normal-notes")
                    if an and nn and an.strip().isdigit() and nn.strip().isdigit():
                        tup_actual, tup_normal = int(an.strip()), int(nn.strip())

                # Beam level 1
                beam_start = beam_cont = beam_end = False
                for b_el in child.findall("beam"):
                    if b_el.get("number", "1") == "1":
                        bt = (b_el.text or "").strip().lower()
                        beam_start = bt == "begin"
                        beam_cont = bt == "continue"
                        beam_end = bt == "end"

                # Lyrics
                lyrics: dict[str, tuple[str, str]] = {}
                for lyr in child.findall("lyric"):
                    vnum = lyr.get("number", "1")
                    txt = lyr.findtext("text")
                    if txt is not None:
                        syl = (lyr.findtext("syllabic") or "single").strip().lower()
                        lyrics[vnum] = (txt.strip(), syl)

                # Event kind
                if is_rest:
                    rest_el = child.find("rest")
                    is_mrest = rest_el is not None and rest_el.get("measure") == "yes"
                    if not print_obj:
                        kind = "space"
                    elif is_mrest:
                        kind = "mrest"
                    else:
                        kind = "rest"
                else:
                    kind = "note"

                graces = pending_grace.pop(stream_key, [])
                ev = VoiceEvent(
                    onset=onset,
                    order=order,
                    duration=dur_q,
                    kind=kind,
                    notes=[note_obj] if note_obj is not None else [],
                    grace=graces,
                    slur_starts=slur_starts,
                    slur_stops=slur_stops,
                    decorations=decs,
                    annotations=annots,
                    beam_start=beam_start,
                    beam_continue=beam_cont,
                    beam_end=beam_end,
                    tuplet_actual=tup_actual,
                    tuplet_normal=tup_normal,
                    tuplet_start=tup_start,
                    tuplet_stop=tup_stop,
                    lyrics=lyrics,
                    written_quarters=written_q,
                )
                events_by_stream[stream_key].append(ev)
                last_event_by_stream[stream_key] = ev
                last_onset = onset
                t += dur_q

        if initial_state is None:
            initial_state = MeasureState(
                divisions=state.divisions,
                fifths=state.fifths,
                mode=state.mode,
                beats=state.beats,
                beat_type=state.beat_type,
                meter_symbol=state.meter_symbol,
                staves=state.staves,
                clefs=dict(state.clefs),
                tempo=state.tempo,
            )

        # Infer bar duration from actual measure events when no <time> signature is present
        bar_q = (
            Fraction(state.beats * 4, state.beat_type)
            if state.beats and state.beat_type
            else None
        )
        if bar_q is None:
            inferred = max(
                (ev.onset + ev.duration for evs in events_by_stream.values() for ev in evs if ev.kind != "inline"),
                default=None,
            )
            if inferred and inferred > 0:
                bar_q = inferred
        measures.append(
            ParsedMeasure(
                number=m_num,
                implicit=implicit,
                events=events_by_stream,
                left_bar=left_bar,
                right_bar=right_bar,
                volta_start=volta_start,
                bar_quarters=bar_q,
                key_change=key_change,
                time_change=time_change,
                clef_changes=clef_changes,
                tempo_change=tempo_change,
            )
        )

    if initial_state is None:
        initial_state = state

    # Ensure every declared staff has at least one stream
    if not seen_streams:
        for s in range(1, state.staves + 1):
            seen_streams[(s, "1")] = len(seen_streams)

    # Stable ordering: by staff ascending, then voice order as first seen
    ordered_streams = sorted(
        seen_streams.keys(),
        key=lambda sv: (sv[0], int(sv[1]) if sv[1].isdigit() else 999, seen_streams[sv]),
    )
    return measures, initial_state, ordered_streams


# ---------------------------------------------------------------------------
# ABC 2.1 Emitter
# ---------------------------------------------------------------------------

def _emit_measure_voice(
    events: list[VoiceEvent],
    unit_quarters: Fraction,
    key_alters: dict[str, int],
    bar_quarters: Fraction | None,
    implicit: bool,
    is_primary_voice: bool,
) -> tuple[str, dict[str, list[str]]]:
    """Serialize one voice of one measure to an ABC bar string and per-verse lyric tokens."""
    if not events:
        if bar_quarters and not implicit:
            tok = "z" if is_primary_voice else "x"
            return f"{tok}{_format_duration(bar_quarters / unit_quarters)}", {}
        if bar_quarters:
            tok = "z" if is_primary_voice else "x"
            return f"{tok}{_format_duration(bar_quarters / unit_quarters)}", {}
        return "", {}

    # Sort events by onset then original parse order
    evs = sorted(events, key=lambda e: (e.onset, e.order))

    # Whole-measure rest shorthand when measure contains a single mrest event
    non_inline = [e for e in evs if e.kind != "inline"]
    if len(non_inline) == 1 and non_inline[0].kind == "mrest" and bar_quarters and not implicit:
        prefix = "".join(e.inline_text for e in evs if e.kind == "inline")
        dur_s = _format_duration(bar_quarters / unit_quarters)
        return f"{prefix}z{dur_s}", {}

    active_alter: dict[tuple[str, int], int] = {}
    for step, alt in key_alters.items():
        for octv in range(-1, 10):
            active_alter[(step, octv)] = alt

    out_tokens: list[str] = []
    verse_tokens: dict[str, list[str]] = defaultdict(list)
    all_verses = sorted({v for e in evs for v in e.lyrics})
    cursor = Fraction(0)

    # Pre-scan tuplet runs so we emit accurate (p:q:r prefixes
    n = len(evs)
    tuplet_prefix_at: dict[int, str] = {}
    i = 0
    while i < n:
        ev = evs[i]
        if ev.tuplet_actual and ev.tuplet_normal:
            p, q = ev.tuplet_actual, ev.tuplet_normal
            # Collect contiguous events belonging to this tuplet run
            j = i
            count = 0
            while j < n:
                ej = evs[j]
                if ej.kind == "inline":
                    j += 1
                    continue
                if ej.tuplet_actual != p or ej.tuplet_normal != q:
                    break
                if j > i and ej.tuplet_start:
                    break
                count += 1
                j += 1
                if ej.tuplet_stop or count == p:
                    break
            if count > 0:
                if p == 3 and q == 2 and count == 3:
                    tuplet_prefix_at[i] = "(3"
                else:
                    tuplet_prefix_at[i] = f"({p}:{q}:{count}"
            i = max(j, i + 1)
        else:
            i += 1

    in_beam = False
    for idx, ev in enumerate(evs):
        if ev.kind == "inline":
            out_tokens.append(ev.inline_text)
            continue

        # Fill any timeline gap with invisible rest `x`
        if ev.onset > cursor + Fraction(1, 1024):
            gap = ev.onset - cursor
            out_tokens.append(f"x{_format_duration(gap / unit_quarters)}")
            cursor = ev.onset

        parts: list[str] = []

        # Tuplet opener
        if idx in tuplet_prefix_at:
            parts.append(tuplet_prefix_at[idx])

        # Slur openers
        if ev.slur_starts:
            parts.append("(" * ev.slur_starts)

        # Annotations (chords, words) and decorations (dynamics, articulations)
        for ann in ev.annotations:
            parts.append(ann)
        for dec in ev.decorations:
            parts.append(dec)

        # Grace notes
        if ev.grace:
            g_chunks: list[str] = []
            slash = ev.grace[0].slash
            for g in ev.grace:
                if len(g.notes) == 1:
                    nd = g.notes[0]
                    gp = _pitch_to_abc(nd.step, nd.octave, nd.alter, active_alter, nd.cautionary)
                else:
                    gp = "[" + "".join(
                        _pitch_to_abc(nd.step, nd.octave, nd.alter, active_alter, nd.cautionary)
                        for nd in g.notes
                    ) + "]"
                g_chunks.append(gp)
            parts.append("{" + ("/" if slash else "") + "".join(g_chunks) + "}")

        # Written duration for ABC (in tuplets, ABC rescales written durations by q/p)
        if ev.tuplet_actual and ev.tuplet_normal:
            written_q = ev.written_quarters or (ev.duration * Fraction(ev.tuplet_actual, ev.tuplet_normal))
        else:
            written_q = ev.duration
        dur_str = _format_duration(written_q / unit_quarters)

        # Note / chord / rest body
        if ev.kind == "note" and ev.notes:
            if len(ev.notes) == 1:
                nd = ev.notes[0]
                body = _pitch_to_abc(nd.step, nd.octave, nd.alter, active_alter, nd.cautionary) + dur_str
                if nd.tie_start:
                    body += "-"
            else:
                # Chord: sort bottom to top for canonical readability
                sorted_notes = sorted(ev.notes, key=lambda d: (d.octave, STEPS.index(d.step), d.alter))
                all_tied = all(d.tie_start for d in sorted_notes)
                inner = []
                for nd in sorted_notes:
                    p_str = _pitch_to_abc(nd.step, nd.octave, nd.alter, active_alter, nd.cautionary)
                    if nd.tie_start and not all_tied:
                        p_str += "-"
                    inner.append(p_str)
                body = "[" + "".join(inner) + "]" + dur_str + ("-" if all_tied else "")
            parts.append(body)

            # Collect lyrics aligned to pitched note events
            is_tie_cont = all(d.tie_stop for d in ev.notes)
            for v in all_verses:
                if v in ev.lyrics:
                    txt, syl = ev.lyrics[v]
                    safe = txt.replace(" ", "~")
                    if syl in ("begin", "middle"):
                        verse_tokens[v].append(f"{safe}-")
                    else:
                        verse_tokens[v].append(safe)
                elif is_tie_cont:
                    verse_tokens[v].append("_")
                else:
                    verse_tokens[v].append("*")
        elif ev.kind == "space":
            parts.append(f"x{dur_str}")
        else:
            parts.append(f"z{dur_str}")

        # Slur closers
        if ev.slur_stops:
            parts.append(")" * ev.slur_stops)

        token = "".join(parts)

        # Beaming: join beamed notes without space; separate non-beamed notes with space
        if ev.beam_continue or ev.beam_end:
            if out_tokens and in_beam:
                out_tokens[-1] += token
            else:
                out_tokens.append(token)
            in_beam = ev.beam_continue
        elif ev.beam_start:
            out_tokens.append(token)
            in_beam = True
        else:
            out_tokens.append(token)
            in_beam = False

        cursor = ev.onset + ev.duration

    return " ".join(out_tokens), verse_tokens


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def musicxml_to_abc(
    xml_source: str | bytes | Path | ET.Element,
    *,
    include_title: bool = False,
    bars_per_line: int = 4,
    default_unit: Fraction | None = None,
) -> str:
    """Convert MusicXML (path, XML string/bytes, .mxl, or Element) to ABC 2.1 text."""
    root = _load_xml_root(xml_source)

    # Part metadata from <part-list>
    part_names: dict[str, tuple[str, str]] = {}
    plist = root.find("part-list")
    if plist is not None:
        for sp in plist.findall("score-part"):
            pid = sp.get("id", "")
            pn_el = sp.find("part-name")
            pa_el = sp.find("part-abbreviation")
            pn = (pn_el.text or "").strip() if pn_el is not None and pn_el.get("print-object") != "no" else ""
            pa = (pa_el.text or "").strip() if pa_el is not None and pa_el.get("print-object") != "no" else ""
            part_names[pid] = (pn, pa)

    xml_parts = root.findall("part")
    if not xml_parts:
        return "X:1\nK:C\n"

    parsed_parts = []
    for p_idx, part in enumerate(xml_parts):
        pid = part.get("id", f"P{p_idx + 1}")
        measures, init_state, streams = _parse_part_measures(part)
        parsed_parts.append((pid, measures, init_state, streams))

    # Global header state from first part
    first_init = parsed_parts[0][2]
    unit = default_unit or _choose_unit_length(first_init.beats, first_init.beat_type)
    unit_quarters = unit * 4  # ABC L:1/8 = 0.5 quarters

    lines: list[str] = ["X:1"]

    if include_title:
        title = (
            root.findtext("work/work-title")
            or root.findtext("movement-title")
            or ""
        ).strip()
        if title:
            lines.append(f"T:{title}")
        for cr in root.findall("identification/creator"):
            if cr.get("type") == "composer" and cr.text and cr.text.strip():
                lines.append(f"C:{cr.text.strip()}")
                break

    # Meter header
    if first_init.meter_symbol == "common":
        lines.append("M:C")
    elif first_init.meter_symbol == "cut":
        lines.append("M:C|")
    elif first_init.beats and first_init.beat_type:
        lines.append(f"M:{first_init.beats}/{first_init.beat_type}")
    else:
        lines.append("M:none")

    lines.append(f"L:{_format_unit_length(unit)}")

    if first_init.tempo:
        lines.append(f"Q:{first_init.tempo}")

    # Build voice registry and %%score layout
    voice_specs: list[dict] = []
    score_groups: list[str] = []
    v_counter = 0

    for p_idx, (pid, measures, init_state, streams) in enumerate(parsed_parts):
        pn, pa = part_names.get(pid, ("", ""))
        by_staff: dict[int, list[tuple[int, str]]] = defaultdict(list)
        for st_num, vid in streams:
            by_staff[st_num].append((st_num, vid))

        staff_exprs: list[str] = []
        for st_num in sorted(by_staff.keys()):
            v_ids_on_staff = []
            for s_idx, (st_n, vid) in enumerate(by_staff[st_num]):
                v_counter += 1
                abc_vid = f"V{v_counter}"
                v_ids_on_staff.append(abc_vid)
                voice_specs.append({
                    "abc_id": abc_vid,
                    "part_idx": p_idx,
                    "staff": st_n,
                    "voice": vid,
                    "is_primary": s_idx == 0,
                    "clef": init_state.clefs.get(st_n, "treble"),
                    "name": pn if (st_num == 1 and s_idx == 0) else "",
                    "snm": pa if (st_num == 1 and s_idx == 0) else "",
                    "init_state": init_state,
                })
            if len(v_ids_on_staff) == 1:
                staff_exprs.append(v_ids_on_staff[0])
            else:
                staff_exprs.append("(" + " ".join(v_ids_on_staff) + ")")

        if len(staff_exprs) > 1:
            score_groups.append("{" + " ".join(staff_exprs) + "}")
        elif staff_exprs:
            score_groups.append(staff_exprs[0])

    single_voice = len(voice_specs) == 1

    if not single_voice:
        lines.append("%%score " + " ".join(score_groups))
        for vs in voice_specs:
            attrs = [f"clef={vs['clef']}"]
            if vs["name"]:
                attrs.append(f'name="{_escape_abc_text(vs["name"])}"')
            if vs["snm"]:
                attrs.append(f'snm="{_escape_abc_text(vs["snm"])}"')
            lines.append(f"V:{vs['abc_id']} " + " ".join(attrs))
        lines.append(f"K:{_format_key(first_init.fifths, first_init.mode)}")
    else:
        clef = voice_specs[0]["clef"]
        clef_sfx = f" clef={clef}" if clef != "treble" else ""
        lines.append(f"K:{_format_key(first_init.fifths, first_init.mode)}{clef_sfx}")

    # Pre-render all measures for each voice so multi-voice scores can be interleaved per system block
    voice_bars: list[tuple[dict, list[str], list[dict[str, list[str]]]]] = []
    max_measures = 0
    for vs in voice_specs:
        _, measures, init_state, _ = parsed_parts[vs["part_idx"]]
        max_measures = max(max_measures, len(measures))
        cur_fifths, cur_mode = init_state.fifths, init_state.mode
        key_alters = _key_alterations(cur_fifths)

        bar_chunks: list[str] = []
        bar_lyrics: list[dict[str, list[str]]] = []
        open_slurs = 0

        for pm in measures:
            inline_prefix: list[str] = []
            if pm.key_change is not None:
                cur_fifths, cur_mode = pm.key_change
                key_alters = _key_alterations(cur_fifths)
                inline_prefix.append(f"[K:{_format_key(cur_fifths, cur_mode)}]")
            if pm.time_change is not None:
                nb, nbt, sym = pm.time_change
                if sym == "common":
                    inline_prefix.append("[M:C]")
                elif sym == "cut":
                    inline_prefix.append("[M:C|]")
                elif nb and nbt:
                    inline_prefix.append(f"[M:{nb}/{nbt}]")
                else:
                    inline_prefix.append("[M:none]")
            if vs["staff"] in pm.clef_changes:
                inline_prefix.append(f"[K:clef={pm.clef_changes[vs['staff']]}]")
            if pm.tempo_change and vs["part_idx"] == 0 and vs["staff"] == 1 and vs["is_primary"]:
                inline_prefix.append(f"[Q:{pm.tempo_change}]")

            stream_evs = pm.events.get((vs["staff"], vs["voice"]), [])
            # Balance slurs across measures so page-mid-slur stops never emit orphan ')'
            for ev in stream_evs:
                if ev.slur_stops > open_slurs:
                    ev.slur_stops = open_slurs
                open_slurs = max(0, open_slurs - ev.slur_stops + ev.slur_starts)
            bar_body, v_lyr = _emit_measure_voice(
                stream_evs,
                unit_quarters=unit_quarters,
                key_alters=key_alters,
                bar_quarters=pm.bar_quarters,
                implicit=pm.implicit,
                is_primary_voice=vs["is_primary"],
            )

            prefix_s = "".join(inline_prefix)
            left = pm.left_bar
            if pm.volta_start:
                left = (left + pm.volta_start) if left else pm.volta_start
            right = pm.right_bar

            bar_str = f"{left}{prefix_s}{bar_body}{right}".strip()
            bar_chunks.append(bar_str)
            bar_lyrics.append(v_lyr)

        voice_bars.append((vs, bar_chunks, bar_lyrics))

    # Emit interleaved system blocks of `bars_per_line` measures across all voices
    step = max(1, bars_per_line)
    for start in range(0, max_measures, step):
        for vs, bar_chunks, bar_lyrics in voice_bars:
            chunk = bar_chunks[start : start + step]
            if not chunk:
                continue
            lyr_chunk = bar_lyrics[start : start + step]
            if not single_voice:
                lines.append(f"[V:{vs['abc_id']}] " + " ".join(chunk))
            else:
                lines.append(" ".join(chunk))
            verses_here = sorted({v for d in lyr_chunk for v in d})
            for v in verses_here:
                bar_texts = [" ".join(d[v]) if d.get(v) else "" for d in lyr_chunk]
                w_line = " | ".join(bar_texts).strip()
                if w_line:
                    lines.append(f"w: {w_line}")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert MusicXML files to ABC 2.1 (clean-room, stdlib only).")
    ap.add_argument("files", nargs="+", help="Input .musicxml / .xml / .mxl files")
    ap.add_argument("-o", "--outdir", help="Write <stem>.abc into this directory instead of stdout")
    ap.add_argument("--title", action="store_true", help="Include T: and C: headers when present in MusicXML")
    ap.add_argument("--bars-per-line", type=int, default=4, help="Measures per ABC staff line (default: 4)")
    args = ap.parse_args(argv)

    outdir = Path(args.outdir) if args.outdir else None
    if outdir:
        outdir.mkdir(parents=True, exist_ok=True)

    for f in args.files:
        p = Path(f)
        abc = musicxml_to_abc(p, include_title=args.title, bars_per_line=args.bars_per_line)
        if outdir:
            (outdir / f"{p.stem}.abc").write_text(abc, encoding="utf-8")
        else:
            sys.stdout.write(abc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
