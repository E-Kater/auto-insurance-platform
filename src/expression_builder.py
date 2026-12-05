"""Buildless, local Streamlit component for drag-and-drop expression editing."""

from pathlib import Path

import streamlit.components.v1 as components

from logical_rules import PARAMETERS


_component = components.declare_component(
    "insurance_expression_builder", path=str(Path(__file__).parent / "components" / "expression_builder"),
)


def expression_builder(document, revision):
    """Return only explicitly submitted drafts; edits stay in the browser."""
    return _component(document=document, revision=revision, parameters=PARAMETERS,
                      default=None, key="logical_expression_builder")
