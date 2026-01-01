"""One ordinary-language sentence naming identities, never coordinates."""

NAMES = {
    "rubber_duck": "toy duck",
    "block": "toy block",
    "car": "toy car",
    "glue_stick": "glue stick",
}
RECEPTACLES = {
    "shallow_bowl": "in the shallow bowl",
    "wooden_tray": "in the wooden tray",
    "ceramic_plate": "on the white plate",
    "cork_coaster": "on the cork mat",
    "fabric_placemat": "on the fabric placemat",
    "wooden_cutting_board": "on the cutting board",
}
ZONES = {
    "left": "left of",
    "right": "right of",
    "rear": "behind",
    "front": "in front of",
}


def mission_text(mission):
    a = mission["assignment"]
    kind = mission["mission_type"]
    clauses = [
        "put the "
        + NAMES.get(n, n)
        + " "
        + (
            RECEPTACLES[d]
            if kind == "copy_placement"
            else "in the zone " + ZONES[d] + " the book"
        )
        for n, d in sorted(a.items())
    ]
    return (", ".join(clauses) + ".").capitalize()
