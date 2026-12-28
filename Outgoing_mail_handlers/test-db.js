
require("dotenv").config();

const pool = require("./src/config/db");

async function testConnection() {
    try {
        const result = await pool.query(`
            SELECT
                current_database() AS database_name,
                current_schema() AS schema_name,
                to_regclass('public.outgoing_emails') AS table_name
        `);

        console.log("Database verification:");
        console.log(result.rows[0]);

    } catch (error) {
        console.error("Database error:", error.message);

    } finally {
        await pool.end();
    }
}

testConnection();
