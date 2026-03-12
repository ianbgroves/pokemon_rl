"""
Event-based Episode Summarizer for Pokemon Red RL agent.

Tracks meaningful state transitions during an episode and produces
human-readable summaries of what the agent did - e.g. "caught a Pokemon",
"leveled up Charmander to 10", "beat Brock", "explored Viridian Forest".

Usage:
    Integrate into RedGymEnv by calling the tracker methods from step() and reset(),
    or use standalone with agent_stats CSVs.
"""

import json
import re
from collections import Counter
from pathlib import Path

# Pokemon species names keyed by Pokemon Red's INTERNAL species IDs.
# These are NOT Pokedex numbers - the game uses a completely scrambled internal table.
# Source: pret/pokered constants/pokemon_constants.asm
# The list-based approach had a bug: a missing glitch slot at 0x98 shifted every
# entry after Starmie by one, causing Bulbasaur (0x99) to show as Venusaur, etc.
POKEMON_NAMES = {
    0x01: "Rhydon",      0x02: "Kangaskhan",  0x03: "Nidoran(M)", 0x04: "Clefairy",
    0x05: "Spearow",     0x06: "Voltorb",     0x07: "Nidoking",   0x08: "Slowbro",
    0x09: "Ivysaur",     0x0A: "Exeggutor",   0x0B: "Lickitung",  0x0C: "Exeggcute",
    0x0D: "Grimer",      0x0E: "Gengar",      0x0F: "Nidoran(F)", 0x10: "Nidoqueen",
    0x11: "Cubone",      0x12: "Rhyhorn",     0x13: "Lapras",     0x14: "Arcanine",
    0x15: "Mew",         0x16: "Gyarados",    0x17: "Shellder",   0x18: "Tentacool",
    0x19: "Gastly",      0x1A: "Scyther",     0x1B: "Staryu",     0x1C: "Blastoise",
    0x1D: "Pinsir",      0x1E: "Tangela",
    # 0x1F, 0x20 = glitch/unused
    0x21: "Growlithe",   0x22: "Onix",        0x23: "Fearow",     0x24: "Pidgey",
    0x25: "Slowpoke",    0x26: "Kadabra",     0x27: "Graveler",   0x28: "Chansey",
    0x29: "Machoke",     0x2A: "Mr. Mime",    0x2B: "Hitmonlee",  0x2C: "Hitmonchan",
    0x2D: "Arbok",       0x2E: "Parasect",    0x2F: "Psyduck",    0x30: "Drowzee",
    0x31: "Golem",
    # 0x32 = glitch
    0x33: "Magmar",
    # 0x34 = glitch
    0x35: "Electabuzz",  0x36: "Magneton",    0x37: "Koffing",
    # 0x38 = glitch
    0x39: "Mankey",      0x3A: "Seel",        0x3B: "Diglett",    0x3C: "Tauros",
    # 0x3D-0x3F = glitch
    0x40: "Farfetch'd",  0x41: "Venonat",     0x42: "Dragonite",
    # 0x43-0x45 = glitch
    0x46: "Doduo",       0x47: "Poliwag",     0x48: "Jynx",       0x49: "Moltres",
    0x4A: "Articuno",    0x4B: "Zapdos",      0x4C: "Ditto",      0x4D: "Meowth",
    0x4E: "Krabby",
    # 0x4F-0x51 = glitch
    0x52: "Vulpix",      0x53: "Ninetales",   0x54: "Pikachu",    0x55: "Raichu",
    # 0x56-0x57 = glitch
    0x58: "Dratini",     0x59: "Dragonair",   0x5A: "Kabuto",     0x5B: "Kabutops",
    0x5C: "Horsea",      0x5D: "Seadra",
    # 0x5E = glitch
    0x5F: "Sandshrew",   0x60: "Sandslash",   0x61: "Omanyte",    0x62: "Omastar",
    0x63: "Jigglypuff",  0x64: "Wigglytuff",  0x65: "Eevee",      0x66: "Flareon",
    0x67: "Jolteon",     0x68: "Vaporeon",    0x69: "Machop",     0x6A: "Zubat",
    0x6B: "Ekans",       0x6C: "Paras",       0x6D: "Poliwhirl",  0x6E: "Poliwrath",
    0x6F: "Weedle",      0x70: "Kakuna",      0x71: "Beedrill",
    # 0x72 = glitch
    0x73: "Dodrio",      0x74: "Primeape",    0x75: "Dugtrio",    0x76: "Venomoth",
    0x77: "Dewgong",
    # 0x78-0x79 = glitch
    0x7A: "Caterpie",    0x7B: "Metapod",     0x7C: "Butterfree", 0x7D: "Machamp",
    # 0x7E = glitch
    0x7F: "Golduck",     0x80: "Hypno",       0x81: "Golbat",     0x82: "Mewtwo",
    0x83: "Snorlax",     0x84: "Magikarp",
    # 0x85-0x86 = glitch
    0x87: "Muk",
    # 0x88 = glitch
    0x89: "Kingler",     0x8A: "Cloyster",
    # 0x8B = glitch
    0x8C: "Electrode",   0x8D: "Clefable",    0x8E: "Weezing",    0x8F: "Persian",
    0x90: "Marowak",
    # 0x91 = glitch
    0x92: "Haunter",     0x93: "Abra",        0x94: "Alakazam",   0x95: "Pidgeotto",
    0x96: "Pidgeot",     0x97: "Starmie",
    # 0x98 = glitch (this missing gap was the root cause of the Bulbasaur->Venusaur bug)
    0x99: "Bulbasaur",   0x9A: "Venusaur",    0x9B: "Tentacruel",
    # 0x9C = glitch
    0x9D: "Goldeen",     0x9E: "Seaking",
    # 0x9F-0xA2 = glitch
    0xA3: "Ponyta",      0xA4: "Rapidash",    0xA5: "Rattata",    0xA6: "Raticate",
    0xA7: "Nidorino",    0xA8: "Nidorina",    0xA9: "Geodude",    0xAA: "Porygon",
    0xAB: "Aerodactyl",
    # 0xAC = glitch
    0xAD: "Magnemite",
    # 0xAE-0xAF = glitch
    0xB0: "Charmander",  0xB1: "Squirtle",    0xB2: "Charmeleon", 0xB3: "Wartortle",
    0xB4: "Charizard",
    # 0xB5 = glitch
    0xB6: "Oddish",      0xB7: "Gloom",       0xB8: "Vileplume",  0xB9: "Bellsprout",
    0xBA: "Weepinbell",  0xBB: "Victreebel",
}

# Map ID -> human-readable name (key locations in early game)
MAP_NAMES = {
    0: "Pallet Town",
    1: "Viridian City",
    2: "Pewter City",
    3: "Cerulean City",
    4: "Lavender Town",
    5: "Vermilion City",
    6: "Celadon City",
    7: "Fuchsia City",
    8: "Cinnabar Island",
    9: "Indigo Plateau",
    10: "Saffron City",
    12: "Route 1",
    13: "Route 2",
    14: "Route 3",
    15: "Route 4",
    16: "Route 5",
    17: "Route 6",
    18: "Route 7",
    19: "Route 8",
    20: "Route 9",
    21: "Route 10",
    22: "Route 11",
    23: "Route 12",
    24: "Route 13",
    25: "Route 14",
    26: "Route 15",
    27: "Route 16",
    28: "Route 17",
    29: "Route 18",
    30: "Route 19",
    31: "Route 20",
    32: "Route 21",
    33: "Route 22",
    34: "Route 23",
    35: "Route 24",
    36: "Route 25",
    37: "Red's House 1F",
    38: "Red's House 2F",
    39: "Blue's House",
    40: "Oak's Lab",
    41: "Viridian Pokecenter",
    42: "Viridian Mart",
    43: "Viridian School",
    44: "Viridian House",
    45: "Viridian Gym",
    46: "Digletts Cave (Route 2)",
    47: "Viridian Forest Gate (S)",
    48: "Route 2 Trade House",
    49: "Route 2 Gate (N)",
    50: "Viridian Forest Gate (N)",
    51: "Viridian Forest",
    52: "Pewter Museum 1F",
    53: "Pewter Museum 2F",
    54: "Pewter Gym",
    55: "Pewter House",
    56: "Pewter Mart",
    57: "Pewter Pokecenter",
    58: "Mt. Moon 1F",
    59: "Mt. Moon B1F",
    60: "Mt. Moon B2F",
    61: "Cerulean House (Trashed)",
    62: "Cerulean House",
    63: "Cerulean Pokecenter",
    64: "Cerulean Gym",
    65: "Cerulean Bike Shop",
    66: "Cerulean Mart",
    67: "Mt. Moon Pokecenter",
    69: "Route 5 Gate",
    70: "Underground Path (Route 5)",
    71: "Daycare",
    72: "Route 6 Gate",
    73: "Underground Path (Route 6)",
    76: "Route 7 Gate",
    77: "Underground Path (Route 7)",
    78: "Underground Path (Route 8)",
    79: "Route 8 Gate",
    88: "Rock Tunnel 1F",
    89: "Power Plant",
    90: "Route 11 Gate 1F",
    91: "Digletts Cave (Route 11)",
    92: "Route 11 Gate 2F",
    93: "Route 12 Gate 1F",
    108: "Pokemon Tower 1F",
    109: "Pokemon Tower 2F",
    110: "Pokemon Tower 3F",
    111: "Pokemon Tower 4F",
    112: "Pokemon Tower 5F",
    113: "Pokemon Tower 6F",
    114: "Pokemon Tower 7F",
    178: "S.S. Anne 1F",
    179: "S.S. Anne 2F",
    180: "S.S. Anne B1F",
    181: "S.S. Anne Deck",
    182: "S.S. Anne Kitchen",
    183: "S.S. Anne Captain's Room",
}

# Badge names in order
BADGE_NAMES = [
    "Boulder Badge",    # Brock
    "Cascade Badge",    # Misty
    "Thunder Badge",    # Lt. Surge
    "Rainbow Badge",    # Erika
    "Soul Badge",       # Koga
    "Marsh Badge",      # Sabrina
    "Volcano Badge",    # Blaine
    "Earth Badge",      # Giovanni
]

ACTION_NAMES = ["Down", "Left", "Right", "Up", "A", "B", "Start"]

# Valid species ID range - 0xFF is the party list terminator, not a real Pokemon
_VALID_SPECIES = set(POKEMON_NAMES.keys())


def pokemon_name(species_id):
    """Get Pokemon name from internal species ID."""
    return POKEMON_NAMES.get(species_id, f"Pokemon#{species_id}")


def map_name(map_id):
    """Get map name from map ID."""
    return MAP_NAMES.get(map_id, f"Map#{map_id}")


class EpisodeEvent:
    """A single meaningful event during an episode."""
    def __init__(self, step, event_type, description, details=None):
        self.step = step
        self.event_type = event_type
        self.description = description
        self.details = details or {}

    def __repr__(self):
        return f"[Step {self.step:>6}] {self.description}"


class EpisodeEventTracker:
    """
    Tracks meaningful state transitions during an episode.

    Call `on_step()` every environment step with the current game state.
    Call `summarize()` at episode end to get a human-readable summary.
    """

    def __init__(self, event_names=None):
        self.event_names = event_names or {}
        self.events = []
        self.reset()

    def reset(self):
        """Reset tracker for a new episode."""
        self.events = []
        self._prev = None
        self._battle_start_step = None
        self._battle_start_hp = None
        self._battle_start_levels = None
        self._battle_start_pcount = None
        self._battle_action_counts = Counter()
        self._maps_visited = []
        self._total_battles = 0
        self._battles_won = 0
        self._battles_fled = 0
        self._battles_caught = 0

    def on_step(self, state):
        """
        Process one step's game state and detect events.

        state should be a dict with keys:
            step, x, y, map, last_action, pcount, levels, levels_sum,
            ptypes, hp, deaths, badge, event, healr,
            in_battle (bool), event_flags_set (dict)
        """
        if self._prev is None:
            self._prev = state.copy()
            self._maps_visited.append(state["map"])
            return

        prev = self._prev
        step = state["step"]

        # --- Map change ---
        if state["map"] != prev["map"]:
            new_map = map_name(state["map"])
            if state["map"] not in self._maps_visited:
                self.events.append(EpisodeEvent(
                    step, "map",
                    f"Entered {new_map} (first visit)",
                    {"map_id": state["map"]}
                ))
            self._maps_visited.append(state["map"])

        # --- Battle start/end ---
        if state["in_battle"] and not prev["in_battle"]:
            self._battle_start_step = step
            self._battle_start_hp = prev["hp"]
            self._battle_start_levels = list(prev["levels"])
            self._battle_start_pcount = prev["pcount"]
            self._battle_action_counts = Counter()
            self._total_battles += 1

        if state["in_battle"]:
            action_name = ACTION_NAMES[state["last_action"]] if state["last_action"] < len(ACTION_NAMES) else "?"
            self._battle_action_counts[action_name] += 1

        if not state["in_battle"] and prev["in_battle"] and self._battle_start_step is not None:
            duration = step - self._battle_start_step
            hp_change = state["hp"] - self._battle_start_hp
            caught = state["pcount"] > self._battle_start_pcount
            leveled = state["levels_sum"] > sum(self._battle_start_levels)

            # Determine outcome - caught counts as a win (you ended the battle successfully)
            if caught:
                outcome = "caught a Pokemon"
                self._battles_won += 1
                self._battles_caught += 1
            elif state["deaths"] > prev["deaths"]:
                outcome = "blacked out"
            elif hp_change < -0.3:
                outcome = "won (took heavy damage)"
                self._battles_won += 1
            elif leveled:
                outcome = "won"
                self._battles_won += 1
            elif hp_change < -0.05:
                outcome = "won (took some damage)"
                self._battles_won += 1
            else:
                # Covers: scripted wins (rival in Oak's lab), runs, and inconclusive
                outcome = "fled or scripted end"
                self._battles_fled += 1

            top_actions = self._battle_action_counts.most_common(3)
            action_str = ", ".join(f"{a}:{c}" for a, c in top_actions)

            self.events.append(EpisodeEvent(
                step, "battle",
                f"Battle ({duration} steps): {outcome} | Actions: [{action_str}]",
                {"duration": duration, "outcome": outcome, "hp_change": hp_change,
                 "actions": dict(self._battle_action_counts)}
            ))
            self._battle_start_step = None

        # --- Caught Pokemon (party size increased while in battle) ---
        # Only count as a catch if it happened during a battle - receiving a starter
        # from Oak or trading also increases pcount, but outside battle.
        if state["pcount"] > prev["pcount"] and prev["in_battle"]:
            new_species = None
            for i, (cur, old) in enumerate(zip(state["ptypes"], prev["ptypes"])):
                # cur must be a valid species ID (not 0x00 uninitialized or 0xFF terminator)
                if cur != old and cur in _VALID_SPECIES:
                    new_species = cur
                    break
            if new_species:
                name = pokemon_name(new_species)
                self.events.append(EpisodeEvent(
                    step, "catch",
                    f"Caught {name}! (party size: {state['pcount']})",
                    {"species": new_species, "party_size": state["pcount"]}
                ))

        # --- Pokemon received (outside battle: starter, trade, gift) ---
        elif state["pcount"] > prev["pcount"] and not prev["in_battle"]:
            new_species = None
            for i, (cur, old) in enumerate(zip(state["ptypes"], prev["ptypes"])):
                if cur != old and cur in _VALID_SPECIES:
                    new_species = cur
                    break
            if new_species:
                name = pokemon_name(new_species)
                self.events.append(EpisodeEvent(
                    step, "receive",
                    f"Received {name} (gift/starter/trade)",
                    {"species": new_species, "party_size": state["pcount"]}
                ))

        # --- Level up (skip old_level == 0: that's a Pokemon being added, not leveling) ---
        if state["levels_sum"] > prev["levels_sum"]:
            for i, (cur, old) in enumerate(zip(state["levels"], prev["levels"])):
                if cur > old and old > 0:  # old > 0 filters out newly received Pokemon
                    species = state["ptypes"][i] if i < len(state["ptypes"]) else 0
                    name = pokemon_name(species) if species in _VALID_SPECIES else f"Pokemon#{species}"
                    self.events.append(EpisodeEvent(
                        step, "level_up",
                        f"{name} leveled up: {old} -> {cur}",
                        {"slot": i, "species": species, "old_level": old, "new_level": cur}
                    ))

        # --- Badge earned ---
        if state["badge"] > prev["badge"]:
            badge_num = state["badge"]
            badge_name = BADGE_NAMES[badge_num - 1] if badge_num <= len(BADGE_NAMES) else f"Badge #{badge_num}"
            self.events.append(EpisodeEvent(
                step, "badge",
                f"Earned {badge_name}! ({badge_num}/8)",
                {"badge_count": badge_num, "badge_name": badge_name}
            ))

        # --- Death / Blackout ---
        if state["deaths"] > prev["deaths"]:
            self.events.append(EpisodeEvent(
                step, "death",
                f"Blacked out! (total deaths: {state['deaths']})",
                {"death_count": state["deaths"]}
            ))

        # --- Significant heal (HP jumped up by >20%, outside battle) ---
        if state["hp"] - prev["hp"] > 0.2 and not state["in_battle"]:
            self.events.append(EpisodeEvent(
                step, "heal",
                f"Healed: {prev['hp']:.0%} -> {state['hp']:.0%} HP",
                {"old_hp": prev["hp"], "new_hp": state["hp"]}
            ))

        # --- New named event flags ---
        if "event_flags_set" in state and "event_flags_set" in prev:
            new_flags = set(state["event_flags_set"].keys()) - set(prev["event_flags_set"].keys())
            for flag_key in new_flags:
                flag_name = state["event_flags_set"][flag_key]
                # Skip generic hex-only flag names (unnamed flags)
                if re.match(r"^[0-9A-Fa-f]{3}$", flag_name):
                    continue
                self.events.append(EpisodeEvent(
                    step, "event_flag",
                    f"Story event: {flag_name}",
                    {"flag_key": flag_key, "flag_name": flag_name}
                ))

        self._prev = state.copy()

    def summarize(self):
        """
        Generate a human-readable episode summary.
        Returns a dict with 'text' (formatted string) and 'stats' (structured data).
        """
        if not self._prev:
            return {"text": "No episode data recorded.", "stats": {}}

        final = self._prev

        unique_maps = list(dict.fromkeys(self._maps_visited))
        maps_str = " -> ".join(map_name(m) for m in unique_maps[:15])
        if len(unique_maps) > 15:
            maps_str += f" ... (+{len(unique_maps) - 15} more)"

        events_by_type = {}
        for e in self.events:
            events_by_type.setdefault(e.event_type, []).append(e)

        # Build party summary using correct species dict lookup
        party = []
        for i in range(final["pcount"]):
            if i < len(final["ptypes"]) and i < len(final["levels"]):
                species = final["ptypes"][i]
                level = final["levels"][i]
                if species in _VALID_SPECIES:
                    party.append(f"{pokemon_name(species)} Lv{level}")

        total_battle_actions = Counter()
        for e in events_by_type.get("battle", []):
            if "actions" in e.details:
                total_battle_actions.update(e.details["actions"])

        lines = []
        lines.append("=" * 60)
        lines.append("EPISODE SUMMARY")
        lines.append("=" * 60)
        lines.append("")

        lines.append(f"Steps: {final['step']:,}")
        lines.append(f"Final HP: {final['hp']:.0%}")
        lines.append(f"Deaths: {final['deaths']}")
        lines.append(f"Badges: {final['badge']}")
        lines.append(f"Party ({final['pcount']}): {', '.join(party) if party else 'None'}")
        lines.append(f"Unique locations: {len(unique_maps)}")
        lines.append("")

        lines.append("--- ROUTE ---")
        lines.append(maps_str)
        lines.append("")

        lines.append("--- KEY EVENTS ---")
        interesting_types = ["badge", "catch", "receive", "level_up", "death", "event_flag"]
        interesting = [e for e in self.events if e.event_type in interesting_types]
        if interesting:
            for e in interesting:
                lines.append(f"  {e}")
        else:
            lines.append("  (no major events)")
        lines.append("")

        lines.append("--- BATTLE BEHAVIOR ---")
        lines.append(f"Total battles: {self._total_battles}")
        if self._total_battles > 0:
            caught_str = f", Caught: {self._battles_caught}" if self._battles_caught else ""
            lines.append(f"  Won: {self._battles_won}, Fled/Other: {self._battles_fled}{caught_str}")
            if total_battle_actions:
                total = sum(total_battle_actions.values())
                action_pcts = sorted(
                    [(a, c / total * 100) for a, c in total_battle_actions.items()],
                    key=lambda x: -x[1]
                )
                lines.append(f"  In-battle action distribution:")
                for action, pct in action_pcts:
                    bar = "#" * int(pct / 2)
                    lines.append(f"    {action:>5}: {pct:5.1f}% {bar}")
        lines.append("")

        lines.append("--- STRATEGY INSIGHTS ---")
        insights = self._infer_strategy(events_by_type, final, unique_maps)
        for insight in insights:
            lines.append(f"  * {insight}")
        lines.append("=" * 60)

        text = "\n".join(lines)

        stats = {
            "total_steps": final["step"],
            "total_battles": self._total_battles,
            "battles_won": self._battles_won,
            "deaths": final["deaths"],
            "badges": final["badge"],
            "party_size": final["pcount"],
            "unique_maps": len(unique_maps),
            "level_sum": final["levels_sum"],
            "events_count": len(self.events),
            "party": party,
        }

        return {"text": text, "stats": stats}

    def _infer_strategy(self, events_by_type, final, unique_maps):
        """Infer high-level strategy from the event log."""
        insights = []

        level_ups = events_by_type.get("level_up", [])
        battles = events_by_type.get("battle", [])

        if len(unique_maps) > 10 and len(level_ups) < 3:
            insights.append("Prioritized exploration over battling")
        elif len(level_ups) > 6 and len(unique_maps) < 5:
            insights.append("Focused on grinding levels in a small area")
        elif len(unique_maps) > 5 and len(level_ups) > 3:
            insights.append("Balanced exploration with level grinding")

        total_battle_actions = Counter()
        for e in battles:
            if "actions" in e.details:
                total_battle_actions.update(e.details["actions"])

        if total_battle_actions:
            total = sum(total_battle_actions.values())
            a_pct = total_battle_actions.get("A", 0) / total * 100
            b_pct = total_battle_actions.get("B", 0) / total * 100

            if a_pct > 40:
                insights.append("Aggressive battler - heavily favors A-button (attack/confirm)")
            if b_pct > 30:
                insights.append("Tends to flee or cancel in battles (heavy B-button usage)")
            if total_battle_actions.get("Down", 0) + total_battle_actions.get("Up", 0) > total * 0.3:
                insights.append("Navigates battle menus actively (likely selecting specific moves)")

        catches = events_by_type.get("catch", [])
        if len(catches) > 2:
            insights.append(f"Active Pokemon collector - caught {len(catches)} Pokemon")
        elif len(catches) == 0 and self._total_battles > 5:
            insights.append("Did not catch any Pokemon despite battling")

        deaths = events_by_type.get("death", [])
        if len(deaths) == 0 and self._total_battles > 3:
            insights.append("Survived all encounters - cautious or strong team")
        elif len(deaths) > 3:
            insights.append(f"Died {len(deaths)} times - struggling or taking risks")

        heals = events_by_type.get("heal", [])
        if len(heals) > 3:
            insights.append("Actively heals - uses Pokemon Centers or items")
        elif len(heals) == 0 and len(deaths) > 0:
            insights.append("Does not heal - fights until blackout")

        badges = events_by_type.get("badge", [])
        if badges:
            insights.append(f"Progressed through gym storyline ({final['badge']} badge(s))")

        if not insights:
            insights.append("Not enough data to infer clear strategy")

        return insights


def summarize_agent_stats(agent_stats, event_names=None):
    """
    Summarize an episode from the agent_stats list (as produced by RedGymEnv).

    Args:
        agent_stats: list of dicts from env.agent_stats
        event_names: optional dict of event flag names

    Returns:
        dict with 'text' and 'stats'
    """
    tracker = EpisodeEventTracker(event_names=event_names)

    for stat in agent_stats:
        state = {
            "step": stat["step"],
            "x": stat["x"],
            "y": stat["y"],
            "map": stat["map"],
            "last_action": stat["last_action"],
            "pcount": stat["pcount"],
            "levels": stat["levels"],
            "levels_sum": stat["levels_sum"],
            "ptypes": stat["ptypes"],
            "hp": stat["hp"],
            "deaths": stat["deaths"],
            "badge": stat["badge"],
            "event": stat["event"],
            "healr": stat["healr"],
            "in_battle": stat.get("in_battle", False),
            "event_flags_set": stat.get("event_flags_set", {}),
        }
        tracker.on_step(state)

    return tracker.summarize()


def summarize_from_csv(csv_path, event_names_path=None):
    """
    Summarize an episode from a saved agent_stats CSV file.

    Args:
        csv_path: path to agent_stats CSV (or .csv.gz)
        event_names_path: optional path to events.json
    """
    import pandas as pd
    import ast

    df = pd.read_csv(csv_path)

    event_names = None
    if event_names_path:
        with open(event_names_path) as f:
            event_names = json.load(f)

    agent_stats = []
    for _, row in df.iterrows():
        stat = {
            "step": int(row["step"]),
            "x": int(row["x"]),
            "y": int(row["y"]),
            "map": int(row["map"]),
            "last_action": int(row["last_action"]),
            "pcount": int(row["pcount"]),
            "levels_sum": int(row["levels_sum"]),
            "hp": float(row["hp"]),
            "deaths": int(row["deaths"]),
            "badge": int(row["badge"]),
            "event": float(row["event"]),
            "healr": float(row["healr"]),
            "in_battle": bool(row.get("in_battle", False)),
        }
        try:
            stat["levels"] = ast.literal_eval(row["levels"])
        except (ValueError, KeyError):
            stat["levels"] = [0] * 6
        try:
            stat["ptypes"] = ast.literal_eval(row["ptypes"])
        except (ValueError, KeyError):
            stat["ptypes"] = [0] * 6

        agent_stats.append(stat)

    return summarize_agent_stats(agent_stats, event_names=event_names)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python episode_summarizer.py <agent_stats.csv[.gz]> [events.json]")
        sys.exit(1)

    csv_path = sys.argv[1]
    events_path = sys.argv[2] if len(sys.argv) > 2 else None

    result = summarize_from_csv(csv_path, events_path)
    print(result["text"])
