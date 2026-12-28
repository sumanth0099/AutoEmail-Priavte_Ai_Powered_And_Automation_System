
const pool = require("../config/db");

async function createAutomaticTasks() {
    const client = await pool.connect();

    try {
        const priority = process.env.AUTO_AI_PRIORITY || "LOW";
        const batchSize = Number(
            process.env.AUTO_AI_BATCH_SIZE || 10
        );

        await client.query("BEGIN");

        const result = await client.query(
            `
            SELECT e.id
            FROM emails e
            WHERE UPPER(e.priority) = UPPER($1)
            AND NOT EXISTS (
                SELECT 1
                FROM ai_email_tasks t
                WHERE t.email_id = e.id
                AND t.creator_type = 'SYSTEM'
            )
            ORDER BY e.created_at ASC
            LIMIT $2
            FOR UPDATE OF e SKIP LOCKED
            `,
            [priority, batchSize]
        );

        let inserted = 0;

        for (const email of result.rows) {
            const insertResult = await client.query(
                `
                INSERT INTO ai_email_tasks (
                    email_id,
                    employee_id,
                    instruction,
                    creator_type,
                    regenerate_ai,
                    status
                )
                VALUES ($1, NULL, NULL, 'SYSTEM', TRUE, 'PENDING')
                ON CONFLICT (email_id)
                WHERE creator_type = 'SYSTEM'
                DO NOTHING
                `,
                [email.id]
            );

            inserted += insertResult.rowCount;
        }

        await client.query("COMMIT");

        return inserted;

    } catch (error) {
        await client.query("ROLLBACK");
        throw error;

    } finally {
        client.release();
    }
}

module.exports = { createAutomaticTasks };
