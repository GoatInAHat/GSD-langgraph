"""The literal renderer: placeholders, strictness and conditionals."""

from __future__ import annotations

import pytest

from gsd_langgraph.prompts import MissingPlaceholder, TemplateSyntaxError, declared_placeholders, render


def test_literal_substitution_keeps_special_sequences_inert() -> None:
    template = "Run {{cmd}} then `${x}` and {% raw %} {not_a_placeholder} {{ spaced }}"
    out = render(template, {"cmd": "echo $& $' $` \\1"})
    assert out == "Run echo $& $' $` \\1 then `${x}` and {% raw %} {not_a_placeholder} {{ spaced }}"


def test_values_are_not_rendered_again() -> None:
    assert render("{{a}} {{b}}", {"a": "{{b}}", "b": "B"}) == "{{b}} B"


def test_missing_placeholder_raises_before_substitution() -> None:
    with pytest.raises(MissingPlaceholder) as info:
        render("{{present}} and {{absent}} and {{also_absent}}", {"present": "x"}, name="pi/prompts/unit")
    assert info.value.names == ["absent", "also_absent"]
    assert "pi/prompts/unit" in str(info.value)


def test_placeholder_inside_a_value_is_not_required() -> None:
    assert render("{{inlined}}", {"inlined": "template with {{other}}"}) == "template with {{other}}"


def test_trim_strips_like_gsd_pi() -> None:
    assert render("\n  body \n\n", {}, trim=True) == "body"


def test_conditionals_keep_one_branch() -> None:
    template = "A{{#if tdd}} tdd on{{else}} tdd off{{/if}}."
    assert render(template, {"tdd": "true"}) == "A tdd on."
    assert render(template, {"tdd": "false"}) == "A tdd off."
    assert render(template, {"tdd": ""}) == "A tdd off."
    assert render("x{{#if f}}y{{/if}}z", {"f": False}) == "xz"


def test_conditionals_nest_and_skip_placeholders_of_dropped_branches() -> None:
    template = "{{#if a}}[{{#if b}}{{val}}{{else}}nob{{/if}}]{{else}}{{other}}{{/if}}"
    assert render(template, {"a": "1", "b": "1", "val": "V"}) == "[V]"
    assert render(template, {"a": "1", "b": "no"}) == "[nob]"
    assert render(template, {"a": "0", "other": "O"}) == "O"


def test_condition_name_must_have_a_value() -> None:
    with pytest.raises(MissingPlaceholder):
        render("{{#if flag}}x{{/if}}", {})


def test_unbalanced_blocks_are_errors() -> None:
    for bad in ("{{#if a}}x", "x{{/if}}", "{{else}}", "{{#if a}}{{else}}{{else}}{{/if}}"):
        with pytest.raises(TemplateSyntaxError):
            render(bad, {"a": "1"})


def test_declared_placeholders_include_conditions() -> None:
    assert declared_placeholders("{{a}} {{#if b}}{{c}}{{/if}}") == {"a", "b", "c"}
