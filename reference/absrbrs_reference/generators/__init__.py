"""Registry of reference generators. Each returns ``(precision_bits, records)``."""

from collections.abc import Callable

from absrbrs_reference.generators import (
    cross_section,
    cross_section_mixing,
    cross_section_pedestal,
    cross_section_taper,
    cross_section_van_vleck_huber,
    faddeeva,
    line_state,
    weideman,
)

Generator = Callable[[], tuple[int, list[dict]]]

GENERATORS: dict[str, Generator] = {
    "cross_section": cross_section.generate,
    "cross_section_lines": cross_section.generate_lines,
    "cross_section_mixing": cross_section_mixing.generate,
    "cross_section_pedestal": cross_section_pedestal.generate,
    "cross_section_taper": cross_section_taper.generate,
    "cross_section_van_vleck_huber": cross_section_van_vleck_huber.generate,
    "faddeeva": faddeeva.generate,
    "line_state": line_state.generate,
    "weideman": weideman.generate,
}
