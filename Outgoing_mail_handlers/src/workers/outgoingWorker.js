
const pool = require("../config/db");
const { callN8nAPI } = require("../services/n8nService");

const POLL_INTERVAL = Number(
    process.env.QUEUE_POLL_INTERVAL_MS || 5000
);

const WAIT_AFTER_ERROR = 5000;

// Claim one eligible email atomically
async function claimNextEmail() {
    const client = await pool.connect();

    try {
        await client.query("BEGIN");

        const result = await client.query(`
            SELECT *
            FROM outgoing_emails
            WHERE status = 'READY'
              AND (scheduled_at IS NULL OR scheduled_at <= NOW())
            ORDER BY created_at ASC, id ASC
            LIMIT 1
            FOR UPDATE SKIP LOCKED
        `);

        if (result.rows.length === 0) {
            await client.query("COMMIT");
            return null;
        }

        const email = result.rows[0];

        const updateResult = await client.query(`
            UPDATE outgoing_emails
            SET status = 'PROCESSING',
                attempts = attempts + 1,
                updated_at = NOW()
            WHERE id = $1
            RETURNING *
        `, [email.id]);

        await client.query("COMMIT");

        return updateResult.rows[0];

    } catch (error) {
        await client.query("ROLLBACK");
        throw error;

    } finally {
        client.release();
    }
}

// Build the payload required by each n8n workflow
function buildPayload(email) {
    switch (email.email_action) {

        case "SEND":
            return {
                id: email.id,
                parent_message_id: email.parent_message_id,
                receiver_email: email.recipient_email,
                subject: email.subject,
                body: email.body
            };

        case "REPLY":
            return {
                id: email.id,
                parent_message_id: email.parent_message_id,
                body: email.body
            };

        case "DELETE":
            return {
                id: email.id,
                parent_message_id: email.parent_message_id
            };

        default:
            throw new Error(
                `Unsupported email action: ${email.email_action}`
            );
    }
}

// Process one claimed email
async function processEmail(email) {
    try {
        console.log(
            `Processing email ID: ${email.id}, Action: ${email.email_action}`
        );

        const payload = buildPayload(email);

        const response = await callN8nAPI(
            email.email_action,
            payload
        );

        // Verify that n8n responded for the correct queue record
        if (Number(response.id) !== Number(email.id)) {
            throw new Error("n8n response ID mismatch");
        }

        await pool.query(`
            UPDATE outgoing_emails
            SET status = 'COMPLETED',
                updated_at = NOW()
            WHERE id = $1
              AND status = 'PROCESSING'
        `, [email.id]);

        console.log(`Email ID ${email.id} completed successfully.`);

    } catch (error) {

        console.error(
            `Email ID ${email.id} failed:`,
            error.message
        );

        const nextStatus =
            email.attempts >= email.max_attempts
                ? "FAILURE"
                : "READY";

        await pool.query(`
            UPDATE outgoing_emails
            SET status = $1,
                updated_at = NOW()
            WHERE id = $2
              AND status = 'PROCESSING'
        `, [nextStatus, email.id]);

        console.log(
            `Email ID ${email.id} updated to ${nextStatus}.`
        );
    }
}

// Automatically process the queue sequentially
async function processQueue() {
    console.log("Outgoing email worker started.");

    while (true) {
        try {
            const email = await claimNextEmail();

            if (!email) {
                await new Promise(resolve =>
                    setTimeout(resolve, POLL_INTERVAL)
                );

                continue;
            }

            await processEmail(email);

        } catch (error) {
            console.error("Queue worker error:", error.message);

            await new Promise(resolve =>
                setTimeout(resolve, WAIT_AFTER_ERROR)
            );
        }
    }
}

module.exports = {
    claimNextEmail,
    processEmail,
    processQueue
};
