"""
Pydantic basics (no API call).

Pydantic checks the data when the program runs. Each step below is one feature
from the video.
"""
from typing import Optional

from pydantic import BaseModel, EmailStr, Field, ValidationError


class Student(BaseModel):
    name: str = "Unknown"                 # default value
    age: Optional[int] = None             # optional field
    email: EmailStr                       # built-in validation (needs pydantic[email])
    cgpa: float = Field(                  # Field: default, limits and description
        default=5.0,
        gt=0,
        lt=10,
        description="CGPA of the student, between 0 and 10",
    )
    roll_no: str = Field(                 # Field: regex pattern
        default="AB123",
        pattern=r"^[A-Z]{2}\d{3}$",
        description="Two capital letters and three digits",
    )


# 1. Default values and optional fields: only the required field is given
print("1. Defaults:   ", Student(email="abc@gmail.com"))

# 2. Coercion: "32" (text) is converted to 32 (number) automatically
student = Student(name="Raja", age="32", email="abc@gmail.com", cgpa=8.5)
print("2. Coercion:   ", repr(student.age), type(student.age).__name__)

# 3. Validation: wrong data is stopped with a clear error
wrong_inputs = {
    "age is text": {"email": "abc@gmail.com", "age": "thirty"},
    "bad email": {"email": "abc"},
    "cgpa too high": {"email": "abc@gmail.com", "cgpa": 12},
    "bad roll number": {"email": "abc@gmail.com", "roll_no": "123"},
    "email missing": {"name": "Raja"},
}
print("3. Validation:")
for label, data in wrong_inputs.items():
    try:
        Student(**data)
    except ValidationError as error:
        print(f"   {label:16} -> {error.errors()[0]['msg']}")

# 4. Convert the object to a dictionary or a JSON string
print("4. Dictionary: ", student.model_dump())
print("   JSON string:", student.model_dump_json())
