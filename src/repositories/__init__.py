"""
Paquete de repositorios que expone repositorios de datos utilizados por la aplicación.

Este archivo importa y re-exporta las clases más usadas para permitir:

    from src.repositories import ProductRepository, SalesRepository

y, si el proyecto está ejecutado desde la raíz y la ruta del proyecto fue añadida
al sys.path, también permitir:

    from repositories import ProductRepository, SalesRepository

Mantener aquí las importaciones mínimas evita romper los tests y los scripts.
"""
from .product_repository import ProductRepository
from .sales_repository import SalesRepository

__all__ = ["ProductRepository", "SalesRepository"]
