"""
TypedDict basics (no API call).

TypedDict describes which keys a dictionary should have and the type of each
value. It only helps the editor (VS Code hints). Python does NOT check it when
the program runs.
"""
from typing import TypedDict


class Person(TypedDict):
    name: str
    age: int


correct: Person = {"name": "Raja", "age": 25}
print("Correct data:", correct)

# age should be an int, but a string is given. No error appears.
wrong: Person = {"name": "Raja", "age": "25"}
print("Wrong data:  ", wrong, "-> accepted, type of age is", type(wrong["age"]).__name__)
