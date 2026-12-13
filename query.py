"""Editable Boolean concept groups and Scopus query formatting."""

import re
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field
from search_query import Query
from search_query.exception import QuerySyntaxError
from search_query.pubmed.parser import PubmedParser

_OPERATORS = {"AND", "OR", "NOT"}
_TOKEN = re.compile(r'"[^"]*"|[()]|[^\s()"]+|"')


def _clean_term(term: str) -> str:
    term = term.strip()
    if not term or '"' in term:
        raise ValueError("A term must be nonempty and contain no double quotes")
    return term


Term = Annotated[str, AfterValidator(_clean_term)]
Group = Annotated[tuple[Term, ...], Field(min_length=1)]


class BooleanQuery(BaseModel):
    """Each required group matches any of its terms. Any exclusion vetoes a match."""

    model_config = ConfigDict(frozen=True)
    groups: tuple[Group, ...] = Field(min_length=1)
    exclusions: tuple[Term, ...] = ()


def _mask_terms(text: str) -> tuple[str, dict[str, str]]:
    """Expose only Boolean structure to the library, hiding Scopus terms from PubMed rules."""
    tokens: list[str] = []
    terms: dict[str, str] = {}
    for token in _TOKEN.findall(text):
        operator = token.upper()
        if operator in _OPERATORS:
            if operator == "NOT" and tokens and tokens[-1] == "AND":
                tokens.pop()  # The library uses binary NOT for Scopus AND NOT.
            tokens.append(operator)
        elif token in ("(", ")"):
            tokens.append(token)
        else:
            if token == '"':
                raise ValueError("Unclosed double quote")
            label = f"term{len(terms)}"
            terms[label] = _clean_term(token.removeprefix('"').removesuffix('"'))
            tokens.append(label)
    if not terms:
        raise ValueError("A query must include at least one search term")
    # Make Scopus precedence explicit for the library's left-to-right parser.
    # The inner pair groups OR terms, the outer pair groups AND before NOT.
    boundaries = {"(": "( ( (", ")": ") ) )", "AND": ") AND (", "NOT": ") ) NOT ( ("}
    expression = " ".join(boundaries.get(token, token) for token in tokens)
    return f"( ( {expression} ) )", terms


def parse_query(text: str) -> BooleanQuery:
    """Parse AND-linked concepts with OR alternatives and NOT or AND NOT exclusions."""
    expression, terms = _mask_terms(text)
    try:
        tree = PubmedParser(expression, silent=True).parse()
    except (QuerySyntaxError, ValueError, IndexError) as exc:
        raise ValueError("Invalid Boolean syntax. Check operators and parentheses.") from exc

    groups: list[tuple[str, ...]] = []
    exclusions: list[str] = []

    def alternatives(node: Query) -> list[str]:
        if node.value == "OR":
            return [term for child in node.children for term in alternatives(child)]
        if node.value not in terms:
            raise ValueError("Use OR within concepts and quote multiword terms")
        return [terms[node.value]]

    def collect(node: Query) -> None:
        if node.value == "AND":
            for child in node.children:
                collect(child)
        elif node.value == "NOT":
            collect(node.children[0])
            for child in node.children[1:]:
                exclusions.extend(alternatives(child))
        else:
            groups.append(tuple(dict.fromkeys(alternatives(node))))

    collect(tree)
    return BooleanQuery(groups=tuple(groups), exclusions=tuple(dict.fromkeys(exclusions)))


def _edit(query: BooleanQuery, group: int | None, term: str, *, remove: bool) -> BooleanQuery:
    groups = list(query.groups)
    if group is not None and not 0 <= group < len(groups):
        raise IndexError("Unknown concept group")
    terms = list(query.exclusions if group is None else groups[group])
    term = _clean_term(term)
    if remove:
        terms.remove(term)
    elif term not in terms:
        terms.append(term)
    if group is None:
        return BooleanQuery(groups=query.groups, exclusions=tuple(terms))
    if not terms:
        raise ValueError("Cannot remove the last term of a required concept")
    groups[group] = tuple(terms)
    return BooleanQuery(groups=tuple(groups), exclusions=query.exclusions)


def add_term(query: BooleanQuery, group: int | None, term: str) -> BooleanQuery:
    """Add a literal to a zero-based group, or to exclusions when group is None."""
    return _edit(query, group, term, remove=False)


def remove_term(query: BooleanQuery, group: int | None, term: str) -> BooleanQuery:
    """Remove a literal without modifying the original query."""
    return _edit(query, group, term, remove=True)


def _format_term(term: str) -> str:
    if term.upper() in _OPERATORS or not re.fullmatch(r"[\w*?-]+", term):
        return f'"{term}"'
    return term


def serialize_query(query: BooleanQuery) -> str:
    """Scope every required concept and the optional exclusion group to TITLE-ABS-KEY."""
    def field(terms: tuple[str, ...]) -> str:
        return "TITLE-ABS-KEY(" + " OR ".join(map(_format_term, terms)) + ")"

    result = " AND ".join(map(field, query.groups))
    if query.exclusions:
        result += " AND NOT " + field(query.exclusions)
    return result
