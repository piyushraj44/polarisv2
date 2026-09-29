"""Vessel profiles and the ice-performance model.

Ice classes follow the IACS Polar Class scheme plus the Finnish-Swedish rules
that most Antarctic tourist and resupply tonnage is actually built to. The
`max_sic` figure is the concentration above which the hull is treated as
unable to proceed independently, and it is what the router uses as a hard
block.

The speed and fuel model is PARAMETRIC. It reproduces the right qualitative
behaviour - transit speed collapses and shaft power climbs as concentration
rises, so fuel per nautical mile rises much faster than either alone - but it
is calibrated from published ice-class descriptions, not from model-basin
tests or a specific ship's trial data. Every number the API returns from it is
labelled an estimate. It is decision support for a human navigator, not a
certified naval-architecture calculation.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from polaris.db.models import IceClass

# Concentration above which each class is treated as unable to proceed alone.
ICE_CLASS_LIMITS: dict[IceClass, float] = {
    IceClass.PC3: 0.95,        # year-round operation in second-year ice
    IceClass.PC5: 0.85,        # year-round in medium first-year ice
    IceClass.PC7: 0.70,        # summer/autumn in thin first-year ice
    IceClass.IA_SUPER: 0.65,
    IceClass.IA: 0.55,
    IceClass.NONE: 0.15,       # open-water hull: the marginal ice zone only
}

# How hard the class hits the wall as it approaches its limit. A heavy
# icebreaker degrades gracefully; an open-water hull does not.
ICE_CLASS_RESILIENCE: dict[IceClass, float] = {
    IceClass.PC3: 1.25,
    IceClass.PC5: 1.45,
    IceClass.PC7: 1.65,
    IceClass.IA_SUPER: 1.80,
    IceClass.IA: 2.00,
    IceClass.NONE: 2.50,
}

MIN_SPEED_FACTOR = 0.25    # a vessel at its rated limit still makes ~1/4 speed
MAX_POWER_FACTOR = 1.85    # shaft power at the limit, relative to open water
KNOTS_TO_KMH = 1.852

# Tonnes of CO2 per tonne of fuel burned: the IMO conversion factor CF for
# diesel/gas oil, ISO 8217 grades DMX through DMB (MEPC.364(79), 2.2.1).
# Gas oil because MARPOL Annex I regulation 43 bans carrying or burning heavy
# grade oil in the Antarctic area, south of 60 S. It is CO2 from combustion,
# on the fuel estimate below: not CO2-equivalent, and nothing upstream of
# the tank.
CO2_PER_TONNE_FUEL = 3.206


def co2_tonnes(fuel_tonnes: float) -> float:
    """CO2 from burning `fuel_tonnes` of gas oil, in tonnes."""
    return float(fuel_tonnes) * CO2_PER_TONNE_FUEL


@dataclass
class VesselProfile:
    """Everything the router needs to know about a ship."""

    ship_id: str
    name: str
    ice_class: IceClass = IceClass.PC5
    length_m: float = 100.0
    draft_m: float = 7.0
    service_speed_kn: float = 12.0
    base_fuel_tph: float = 1.1          # tonnes/hour at service speed, open water
    flag: str | None = None

    @property
    def max_sic(self) -> float:
        return ICE_CLASS_LIMITS[self.ice_class]

    @property
    def resilience(self) -> float:
        return ICE_CLASS_RESILIENCE[self.ice_class]

    @property
    def service_speed_kmh(self) -> float:
        return self.service_speed_kn * KNOTS_TO_KMH

    def as_dict(self) -> dict:
        d = asdict(self)
        d["ice_class"] = self.ice_class.value
        d["max_sic"] = self.max_sic
        d["service_speed_kmh"] = round(self.service_speed_kmh, 2)
        return d

    @classmethod
    def from_orm(cls, vessel) -> "VesselProfile":
        return cls(
            ship_id=vessel.ship_id, name=vessel.name, ice_class=vessel.ice_class,
            length_m=vessel.length_m, draft_m=vessel.draft_m,
            service_speed_kn=vessel.service_speed_kn,
            base_fuel_tph=vessel.base_fuel_tph, flag=vessel.flag,
        )

    # ------------------------------------------------------------- physics ---
    def speed_factor(self, sic: np.ndarray | float) -> np.ndarray:
        """Fraction of service speed achievable at a given concentration.

        1.0 in open water, falling to MIN_SPEED_FACTOR at the class limit.
        Cells above the limit are blocked by the router, so the curve is only
        ever evaluated inside the vessel's rated envelope.
        """
        ratio = np.clip(np.asarray(sic, dtype=float) / max(self.max_sic, 1e-6), 0.0, 1.0)
        factor = 1.0 - (1.0 - MIN_SPEED_FACTOR) * ratio ** self.resilience
        return np.clip(factor, MIN_SPEED_FACTOR, 1.0)

    def power_factor(self, sic: np.ndarray | float) -> np.ndarray:
        """Shaft power relative to open water. Rises as the ice thickens."""
        ratio = np.clip(np.asarray(sic, dtype=float) / max(self.max_sic, 1e-6), 0.0, 1.0)
        return 1.0 + (MAX_POWER_FACTOR - 1.0) * ratio ** 1.4

    def hours_per_km(self, sic: np.ndarray | float) -> np.ndarray:
        return 1.0 / (self.service_speed_kmh * self.speed_factor(sic))

    def tonnes_per_km(self, sic: np.ndarray | float) -> np.ndarray:
        """Fuel per kilometre. Slower AND thirstier, which is why ice is costly."""
        return self.base_fuel_tph * self.power_factor(sic) * self.hours_per_km(sic)

    def can_transit(self, sic: np.ndarray | float) -> np.ndarray:
        return np.asarray(sic, dtype=float) <= self.max_sic


# Demo fleet: four hulls that step down the ice-class ladder, each one
# reaching visibly fewer stations than the one above it. Every profile is a
# modelled class profile calibrated from published particulars, never the
# ship it is calibrated to. A PC7 profile and an unstrengthened charter were
# removed: on every demonstration date the PC7 reached exactly the legs the
# 1A Super reaches, and the charter only repeated the 1A expedition hull's
# refusals, so neither taught a judge anything the others do not.
DEMO_VESSELS: list[dict] = [
    {
        "ship_id": "POLARIS-DEMO-1",
        "name": "PC5 resupply vessel",
        "flag": "India",
        "ice_class": IceClass.PC5,
        "length_m": 134.0, "draft_m": 7.65,
        "service_speed_kn": 14.0, "base_fuel_tph": 0.80,
        "is_demo": True,
        "notes": ("Class profile for Antarctic station resupply of the type used "
                  "for Indian NCPOR runs to Maitri and Bharati. Particulars and "
                  "consumption calibrated to the published figures for S.A. "
                  "Agulhas II (134 m, 12 MW diesel-electric, 14-25 t/day at "
                  "14 kn). A modelled profile, not that ship, and not an "
                  "operational endorsement."),
    },
    {
        "ship_id": "POLARIS-DEMO-2",
        "name": "PC3 heavy icebreaker",
        "flag": "Australia",
        "ice_class": IceClass.PC3,
        "length_m": 160.3, "draft_m": 9.3,
        "service_speed_kn": 12.0, "base_fuel_tph": 0.77,
        "is_demo": True,
        "notes": ("Heavy icebreaking research and resupply profile, calibrated to "
                  "the published particulars of RSV Nuyina (160.3 m, 2 x 9,600 kW, "
                  "1,671 t bunkers, 90-day endurance, which implies roughly "
                  "16-19 t/day on open-water transit). A modelled profile, not "
                  "that ship."),
    },
    {
        "ship_id": "POLARIS-DEMO-3",
        "name": "1A expedition vessel",
        "flag": "Norway",
        "ice_class": IceClass.IA,
        "length_m": 105.0, "draft_m": 4.9,
        "service_speed_kn": 9.1, "base_fuel_tph": 0.35,
        "is_demo": True,
        "notes": ("Expedition-cruise profile calibrated to the published "
                  "consumption for M/S Expedition (6.28 t/day propulsion at "
                  "9.1 kn plus 2.02 t/day auxiliary). Low ice class on purpose: "
                  "it is the class most Antarctic tourist tonnage is built to, "
                  "and the most exposed to closing pack."),
    },
    {
        "ship_id": "POLARIS-DEMO-4",
        "name": "1A Super research vessel",
        "flag": "United Kingdom",
        "ice_class": IceClass.IA_SUPER,
        "length_m": 129.0, "draft_m": 7.0,
        "service_speed_kn": 13.0, "base_fuel_tph": 0.72,
        "is_demo": True,
        "notes": ("Ice-strengthened polar research profile in the size and power "
                  "band of RRS Sir David Attenborough. A modelled profile, not "
                  "that ship."),
    },
]


def default_profile() -> VesselProfile:
    v = DEMO_VESSELS[0]
    return VesselProfile(
        ship_id=v["ship_id"], name=v["name"], ice_class=v["ice_class"],
        length_m=v["length_m"], draft_m=v["draft_m"],
        service_speed_kn=v["service_speed_kn"], base_fuel_tph=v["base_fuel_tph"],
        flag=v["flag"],
    )


def performance_table(profile: VesselProfile) -> list[dict]:
    """Speed and fuel across the concentration range. Used in the API docs."""
    rows = []
    for sic in (0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95):
        transitable = bool(profile.can_transit(sic))
        rows.append({
            "sic": sic,
            "can_transit": transitable,
            "speed_kn": round(float(profile.service_speed_kn
                                    * profile.speed_factor(sic)), 2) if transitable else 0.0,
            "fuel_t_per_100km": round(float(profile.tonnes_per_km(sic)) * 100.0, 2)
            if transitable else None,
        })
    return rows
