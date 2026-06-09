from pathlib import Path
from typing import List, Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel


app = FastAPI(title="SLAU Solver", version="1.1.0")

SUPPORTED_METHODS = {"numpy", "gauss", "cramer"}
EPSILON = 1e-12


class EquationSystem(BaseModel):
    matrix_a: List[List[float]]
    vector_b: List[float]
    method: Literal["numpy", "gauss", "cramer"] = "numpy"


def validate_system(matrix_a: List[List[float]], vector_b: List[float]) -> tuple[np.ndarray, np.ndarray]:
    if not matrix_a:
        raise HTTPException(status_code=400, detail="Матрица не должна быть пустой.")

    size = len(matrix_a)

    if len(vector_b) != size:
        raise HTTPException(
            status_code=400,
            detail="Количество значений справа должно совпадать с размером матрицы.",
        )

    for row in matrix_a:
        if len(row) != size:
            raise HTTPException(status_code=400, detail="Матрица должна быть квадратной.")

    a = np.array(matrix_a, dtype=float)
    b = np.array(vector_b, dtype=float)

    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise HTTPException(status_code=400, detail="Все поля должны содержать числа.")

    return a, b


def solve_by_numpy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.solve(a, b)
    except np.linalg.LinAlgError as error:
        raise HTTPException(status_code=400, detail="У системы нет единственного решения.") from error


def solve_by_gauss(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    matrix = a.astype(float).copy()
    vector = b.astype(float).copy()
    size = len(vector)

    for pivot_index in range(size):
        pivot_row = pivot_index + int(np.argmax(np.abs(matrix[pivot_index:, pivot_index])))

        if abs(matrix[pivot_row, pivot_index]) < EPSILON:
            raise HTTPException(status_code=400, detail="У системы нет единственного решения.")

        if pivot_row != pivot_index:
            matrix[[pivot_index, pivot_row]] = matrix[[pivot_row, pivot_index]]
            vector[[pivot_index, pivot_row]] = vector[[pivot_row, pivot_index]]

        for row_index in range(pivot_index + 1, size):
            factor = matrix[row_index, pivot_index] / matrix[pivot_index, pivot_index]
            matrix[row_index, pivot_index:] -= factor * matrix[pivot_index, pivot_index:]
            vector[row_index] -= factor * vector[pivot_index]

    solution = np.zeros(size, dtype=float)

    for row_index in range(size - 1, -1, -1):
        diagonal = matrix[row_index, row_index]
        if abs(diagonal) < EPSILON:
            raise HTTPException(status_code=400, detail="У системы нет единственного решения.")

        solution[row_index] = (
            vector[row_index] - np.dot(matrix[row_index, row_index + 1 :], solution[row_index + 1 :])
        ) / diagonal

    return solution


def solve_by_cramer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    determinant = float(np.linalg.det(a))
    if abs(determinant) < EPSILON:
        raise HTTPException(status_code=400, detail="У системы нет единственного решения.")

    size = len(b)
    solution = np.zeros(size, dtype=float)

    for column_index in range(size):
        modified_matrix = a.copy()
        modified_matrix[:, column_index] = b
        solution[column_index] = float(np.linalg.det(modified_matrix)) / determinant

    return solution


def solve_system_by_method(a: np.ndarray, b: np.ndarray, method: str) -> np.ndarray:
    if method not in SUPPORTED_METHODS:
        raise HTTPException(status_code=400, detail="Неизвестный метод решения.")

    if method == "numpy":
        return solve_by_numpy(a, b)
    if method == "gauss":
        return solve_by_gauss(a, b)
    return solve_by_cramer(a, b)


@app.post("/solve")
async def solve_system(data: EquationSystem):
    a, b = validate_system(data.matrix_a, data.vector_b)
    solution = solve_system_by_method(a, b, data.method)

    return {
        "solution": [round(float(value), 10) for value in solution],
        "determinant": round(float(np.linalg.det(a)), 10),
        "method": data.method,
    }


@app.get("/", response_class=HTMLResponse)
async def get_index():
    return Path("index.html").read_text(encoding="utf-8")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
