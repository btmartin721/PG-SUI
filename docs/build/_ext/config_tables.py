"""Render release configuration values directly from PG-SUI's dataclasses."""

import json
from dataclasses import asdict
from pathlib import Path

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.util.docutils import SphinxDirective

from pgsui.data_processing import containers


class ConfigTable(SphinxDirective):
    """Show default and preset values for one model configuration."""

    required_arguments = 1

    def run(self) -> list[nodes.Node]:
        """Return a table grouped by configuration block."""
        self.env.note_dependency(str(Path(containers.__file__).resolve()))
        config_type = getattr(containers, self.arguments[0])
        presets = ("fast", "balanced", "thorough")
        configs = [asdict(config_type())]
        configs.extend(asdict(config_type.from_preset(name)) for name in presets)

        lines = [".. list-table::", "   :header-rows: 1", ""]
        lines.extend(["   * - YAML key", "     - Default"])
        lines.extend(f"     - {name.title()}" for name in presets)
        for block, fields in configs[0].items():
            for key in fields:
                lines.append(f"   * - ``{block}.{key}``")
                for config in configs:
                    value = json.dumps(config[block][key], ensure_ascii=False)
                    lines.append(f"     - ``{value}``")
        return self.parse_text_to_nodes("\n".join(lines))


def setup(app: Sphinx) -> dict[str, bool]:
    """Register the configuration table directive."""
    app.add_directive("pgsui-config", ConfigTable)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
