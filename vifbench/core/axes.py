from __future__ import annotations

from dataclasses import dataclass


a1_co = "a1_co"
a2_cross = "a2_cross"
a3_disembodied = "a3_disembodied"
# A2 subtype: cross-demonstrator video instruction by a (rendered, kinematic) human
# hand instead of robosuite's Sawyer.  It is a separate A value rather than a
# fifth Cell field so cell strings, dicts and every existing a1/a2/a3 cell stay
# unchanged; ``A`` (the primary levels enumerated by sweeps) does not list it,
# ``A_ALL`` does, and ``A_PARENT`` maps it back to A2 for aggregation.
a2h_human = "a2h_human"

b1_transport = "b1_transport"
b2_induction = "b2_induction"

c1_text = "c1_text"
c2_video = "c2_video"
c3_redundant = "c3_redundant"
c4a_additive = "c4a_additive"
c4b_disambiguating = "c4b_disambiguating"
c4c_corrective = "c4c_corrective"

# D codes follow the bilingual master design doc (v1, 2026-08-11):
#   D1 selection, D2 order, D3 contact geometry, D4 path geometry,
#   D5 topology, D6 temporal profile, D7 relational structure,
#   D8 mission rule, D9 constraints, D10 persistent product state.
# Implemented so far: D1, D2, D4, D5, D6, D7, D8, D9 (renumbered from the
# prototype codes on 2026-08-15; D1 added later).
# d0_correspondence is a TEMPORARY out-of-master placeholder for
# organize's (formerly token_arrange) explicit-assignment family (was d2_correspondence):
# the master classifies it under D7 relational structure, which requires
# a family-dispatch change queued as migration step 2.
d1_selection = "d1_selection"
d2_order = "d2_order"
d3_contact_geometry = "d3_contact_geometry"
d4_path_geometry = "d4_path_geometry"
d5_topology = "d5_topology"
d6_temporal_profile = "d6_temporal_profile"
d0_correspondence = "d0_correspondence"
d7_relational_structure = "d7_relational_structure"
d8_latent_rule = "d8_latent_rule"
d9_constraints = "d9_constraints"
# d10: the final product or material state differs (master D12).
d10_product_state = "d10_product_state"

A = (a1_co, a2_cross, a3_disembodied)
A_SUBTYPES = (a2h_human,)
A_ALL = A + A_SUBTYPES
A_PARENT = {a1_co: a1_co, a2_cross: a2_cross, a3_disembodied: a3_disembodied, a2h_human: a2_cross}
B = (b1_transport, b2_induction)
C = (
    c1_text,
    c2_video,
    c3_redundant,
    c4a_additive,
    c4b_disambiguating,
    c4c_corrective,
)
D = (
    d0_correspondence,
    d1_selection,
    d2_order,
    d3_contact_geometry,
    d4_path_geometry,
    d5_topology,
    d6_temporal_profile,
    d7_relational_structure,
    d8_latent_rule,
    d9_constraints,
    d10_product_state,
)

_SHORT = {
    a1_co: "a1",
    a2_cross: "a2",
    a3_disembodied: "a3",
    a2h_human: "a2h",
    b1_transport: "b1",
    b2_induction: "b2",
    c1_text: "c1",
    c2_video: "c2",
    c3_redundant: "c3",
    c4a_additive: "c4a",
    c4b_disambiguating: "c4b",
    c4c_corrective: "c4c",
    d0_correspondence: "d0",
    d1_selection: "d1",
    d2_order: "d2",
    d3_contact_geometry: "d3",
    d4_path_geometry: "d4",
    d5_topology: "d5",
    d6_temporal_profile: "d6",
    d7_relational_structure: "d7",
    d8_latent_rule: "d8",
    d9_constraints: "d9",
    d10_product_state: "d10",
}
_LONG = {short: long for long, short in _SHORT.items()}


@dataclass(frozen=True)
class Cell:
    a: str
    b: str
    c: str
    d: str

    def __post_init__(self) -> None:
        for name, value, allowed in (
            ("a", self.a, A_ALL),
            ("b", self.b, B),
            ("c", self.c, C),
            ("d", self.d, D),
        ):
            if value not in allowed:
                raise ValueError(f"unknown {name.upper()} factor: {value!r}")

    def format(self) -> str:
        return ".".join(_SHORT[value] for value in (self.a, self.b, self.c, self.d))

    def __str__(self) -> str:
        return self.format()

    def to_dict(self) -> dict[str, str]:
        return {"a": self.a, "b": self.b, "c": self.c, "d": self.d}

    @classmethod
    def from_dict(cls, value: dict[str, str]) -> Cell:
        return cls(value["a"], value["b"], value["c"], value["d"])

    @classmethod
    def parse(cls, value: str) -> Cell:
        fields = value.split(".")
        if len(fields) != 4:
            raise ValueError(f"invalid cell: {value!r}")
        try:
            return cls(*(_LONG[field] for field in fields))
        except KeyError as exc:
            raise ValueError(f"invalid cell: {value!r}") from exc


CellId = Cell


def a_level(value: str) -> str:
    """Primary A level of an A value (``a2h_human`` -> ``a2_cross``)."""

    try:
        return A_PARENT[value]
    except KeyError as exc:
        raise ValueError(f"unknown A factor: {value!r}") from exc
