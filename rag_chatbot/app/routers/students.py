"""Student CRUD endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Student
from app.schemas import StudentCreate, StudentResponse, StudentUpdate

router = APIRouter(prefix="/students", tags=["students"])
DatabaseSession = Annotated[Session, Depends(get_db)]


@router.post(
    "",
    response_model=StudentResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_student(student_data: StudentCreate, db: DatabaseSession) -> Student:
    """Create a student, rejecting email addresses already in use."""
    existing_student = db.scalar(
        select(Student).where(Student.email == str(student_data.email))
    )
    if existing_student:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A student with this email already exists.",
        )

    student = Student(**student_data.model_dump())
    db.add(student)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A student with this email already exists.",
        ) from None
    db.refresh(student)
    return student


@router.get("", response_model=list[StudentResponse])
def get_students(db: DatabaseSession) -> list[Student]:
    """Return all students."""
    return list(db.scalars(select(Student).order_by(Student.id)).all())


@router.get("/{student_id}", response_model=StudentResponse)
def get_student(student_id: int, db: DatabaseSession) -> Student:
    """Return one student or a 404 response."""
    student = db.get(Student, student_id)
    if student is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Student not found.",
        )
    return student


@router.put("/{student_id}", response_model=StudentResponse)
def update_student(
    student_id: int,
    student_data: StudentUpdate,
    db: DatabaseSession,
) -> Student:
    """Replace a student's details."""
    student = db.get(Student, student_id)
    if student is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Student not found.",
        )

    duplicate = db.scalar(
        select(Student).where(
            Student.email == str(student_data.email),
            Student.id != student_id,
        )
    )
    if duplicate:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A student with this email already exists.",
        )

    for field, value in student_data.model_dump().items():
        setattr(student, field, value)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A student with this email already exists.",
        ) from None
    db.refresh(student)
    return student


@router.delete(
    "/{student_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
def delete_student(student_id: int, db: DatabaseSession) -> Response:
    """Delete one student or return a 404 response."""
    student = db.get(Student, student_id)
    if student is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Student not found.",
        )
    db.delete(student)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
