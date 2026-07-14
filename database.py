import sqlite3


def create_database():
    connection = sqlite3.connect("smartdetect.db")
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


def register_user(full_name, username, email, password):
    connection = sqlite3.connect("smartdetect.db")
    cursor = connection.cursor()

    try:
        cursor.execute("""
            INSERT INTO users(full_name, username, email, password)
            VALUES (?, ?, ?, ?)
        """, (full_name, username, email, password))

        connection.commit()
        return True

    except sqlite3.IntegrityError:
        return False

    finally:
        connection.close()
def get_user(username):
    connection = sqlite3.connect("smartdetect.db")

    cursor = connection.cursor()

    cursor.execute(
        "SELECT * FROM users WHERE username=?",
        (username,)
    )

    user = cursor.fetchone()

    connection.close()

    return user