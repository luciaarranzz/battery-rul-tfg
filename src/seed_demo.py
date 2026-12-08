"""Crea las cuentas y el vehículo de demostración de la app.

Son datos ficticios para que cualquiera pueda probar la app sin preparar
nada: un usuario, un administrador y cuatro vehículos con su historial
(los de ``demo_vehiculo_nuevo.csv``, de una batería de test). Solo se crean
si la base de datos está vacía; para volver al estado inicial basta con
borrar ``data/app.db``.

Uso:  python -m src.seed_demo
"""
from pathlib import Path

from src import db
from src.data.bms_csv import procesar_csv
from src.inference import indicadores_por_ciclo
from src.utils import get_logger

log = get_logger(__name__)

# (nombre, contraseña, rol). Cuentas de demostración, documentadas en la memoria.
USUARIO_DEMO = ("demo", "demo2026", "usuario")
ADMIN_DEMO = ("admin", "admin2026", "administrador")
# (matrícula, tipo de vehículo, CSV con su historial)
VEHICULOS_DEMO = [
    ("1234BCD", "Urbano", Path("data/demo/demo_vehiculo_nuevo.csv")),
    ("2345CDF", "Berlina", Path("data/demo/demo_berlina.csv")),
    ("3456DGH", "SUV", Path("data/demo/demo_suv.csv")),
    ("4567FJK", "Furgoneta", Path("data/demo/demo_furgoneta.csv")),
]


def sembrar(conn, vehiculos=VEHICULOS_DEMO) -> bool:
    """Crea los datos de demostración si no hay ningún usuario. Devuelve si los ha creado."""
    if conn.execute("SELECT COUNT(*) FROM usuarios").fetchone()[0] > 0:
        return False

    # Se leen los CSV antes de tocar la base, para no dejarla a medias si falla
    procesados = []
    for matricula, tipo, csv in vehiculos:
        resultado = procesar_csv(csv)
        if resultado.errores:
            raise ValueError(f"El CSV de {matricula} no es válido: {'; '.join(resultado.errores)}")
        procesados.append((matricula, tipo, resultado))

    usuario_id = db.crear_usuario(conn, *USUARIO_DEMO)
    db.crear_usuario(conn, *ADMIN_DEMO)
    for matricula, tipo, resultado in procesados:
        db.crear_vehiculo(conn, matricula, usuario_id, tipo)
        n_ciclos = db.guardar_ciclos(conn, matricula, indicadores_por_ciclo(resultado.ciclos))
        log.info("Vehículo de demostración %s (%s) con %d ciclos.", matricula, tipo, n_ciclos)
    return True


def main():
    conn = db.conectar()
    try:
        if not sembrar(conn):
            log.info("La base de datos ya tiene usuarios; no se ha cambiado nada.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()