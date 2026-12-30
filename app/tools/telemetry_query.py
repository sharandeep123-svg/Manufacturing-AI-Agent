
import math

import mysql.connector
from mysql.connector import Error

from app.config import (
    DB_HOST,
    DB_PORT,
    DB_USER,
    DB_PASSWORD,
    DB_NAME,
)


def query_machining_data(
    machine_id=None,
    temperature_condition=None,
    limit=20
):
    """
    Retrieve experimental machining records from MySQL.

    Data source: manufacturing_db.prep_1

    IMPORTANT:
    - machine_id is temporarily mapped to Tool_ID.
    - Tool_ID is not a verified physical Machine_ID.
    - Dataset contains experimental machining data,
      not live CNC sensor telemetry.
    - Records are sorted consistently for reproducible analysis.
    """

    # --------------------------------------------------
    # STEP 1: VALIDATE LIMIT
    # --------------------------------------------------

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or not 1 <= limit <= 100
    ):
        return {
            "status": "error",
            "message": "Limit must be an integer between 1 and 100."
        }

    # --------------------------------------------------
    # STEP 2: VALIDATE MACHINE ID
    # --------------------------------------------------

    if machine_id is not None:

        try:
            if isinstance(machine_id, bool):
                raise ValueError

            machine_id = int(machine_id)

            if machine_id < 1:
                raise ValueError

        except (ValueError, TypeError, OverflowError):

            return {
                "status": "error",
                "message": "Machine_ID must be a positive integer."
            }

    # --------------------------------------------------
    # STEP 3: VALIDATE TEMPERATURE CONDITION
    # --------------------------------------------------

    if temperature_condition is not None:

        try:
            if isinstance(temperature_condition, bool):
                raise ValueError

            temperature_condition = float(
                temperature_condition
            )

            if not math.isfinite(temperature_condition):
                raise ValueError

        except (ValueError, TypeError, OverflowError):

            return {
                "status": "error",
                "message": "TCond must be a valid finite number."
            }

    connection = None
    cursor = None

    try:

        # --------------------------------------------------
        # STEP 4: CONNECT TO MYSQL
        # --------------------------------------------------

        connection = mysql.connector.connect(
            host=DB_HOST,
            port=DB_PORT,
            user=DB_USER,
            password=DB_PASSWORD,
            database=DB_NAME,
            connection_timeout=10
        )

        if not connection.is_connected():

            return {
                "status": "error",
                "message": "Could not establish a MySQL connection."
            }

        cursor = connection.cursor(
            dictionary=True
        )

        # --------------------------------------------------
        # STEP 5: PREPARE SQL QUERY
        # --------------------------------------------------

        query = """
            SELECT
                Run_ID,
                Exp,
                Replica,
                Tool_ID,
                `Group`,
                Subgroup,
                Position,
                `Condition`,
                TCond,
                Machined_length,
                Init_diameter,
                Final_diameter,
                CTime,
                R_measurement,
                ap,
                vc,
                f,
                Ra,
                Rz,
                Rsk,
                Rku,
                RSm,
                Rt
            FROM prep_1
            WHERE 1=1
        """

        params = []

        # Temporary mapping:
        # API machine_id -> MySQL Tool_ID

        if machine_id is not None:

            query += " AND Tool_ID = %s"

            params.append(machine_id)

        # Optional experimental condition filter

        if temperature_condition is not None:

            query += " AND TCond = %s"

            params.append(temperature_condition)

        # --------------------------------------------------
        # STEP 6: SORT EXPERIMENTAL RECORDS
        # --------------------------------------------------

        query += """
            ORDER BY
                TCond ASC,
                R_measurement ASC,
                Position ASC
            LIMIT %s
        """

        params.append(limit)

        # --------------------------------------------------
        # STEP 7: EXECUTE QUERY
        # --------------------------------------------------

        cursor.execute(
            query,
            tuple(params)
        )

        records = cursor.fetchall()

        # --------------------------------------------------
        # STEP 8: RETURN STRUCTURED RESPONSE
        # --------------------------------------------------

        return {
            "status": "success",

            "data_source": f"{DB_NAME}.prep_1",

            "data_type": "experimental_machining_data",

            "machine_id_filter": machine_id,

            "filter_mapping": (
                "machine_id maps to Tool_ID temporarily"
            ),

            "total_records_returned": len(records),

            "filters": {
                "machine_id": machine_id,
                "temperature_condition": temperature_condition
            },

            "records": records
        }

    except Error as error:

        # Do not expose database credentials or connection
        # configuration in the returned error message.

        return {
            "status": "error",
            "message": "MySQL database operation failed.",
            "error_code": getattr(error, "errno", None)
        }

    except Exception:

        return {
            "status": "error",
            "message": "An unexpected error occurred while retrieving machining data."
        }

    finally:

        # --------------------------------------------------
        # STEP 9: SAFELY CLOSE DATABASE RESOURCES
        # --------------------------------------------------

        if cursor is not None:

            try:
                cursor.close()
            except Exception:
                pass

        if connection is not None:

            try:
                connection.close()
            except Exception:
                pass


# ======================================================
# STANDALONE TESTING
# ======================================================

if __name__ == "__main__":

    result = query_machining_data(
        machine_id=81,
        limit=20
    )

    print("\nMachining Data Query Result")
    print("=" * 60)

    print("Status:", result["status"])

    if result["status"] == "success":

        print("Data source:", result["data_source"])

        print("Data type:", result["data_type"])

        print("Tool ID filter:", result["machine_id_filter"])

        print(
            "Records returned:",
            result["total_records_returned"]
        )

        print("\nExperimental Measurements")
        print("-" * 60)

        for record in result["records"]:

            print(
                "TCond:", record["TCond"],
                "| Measurement:", record["R_measurement"],
                "| Position:", record["Position"],
                "| Ra:", record["Ra"],
                "| Rz:", record["Rz"]
            )

    else:

        print("Error:", result["message"])
