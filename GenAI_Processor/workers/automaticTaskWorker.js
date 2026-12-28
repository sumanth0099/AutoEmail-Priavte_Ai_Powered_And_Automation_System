
const {
    createAutomaticTasks
} = require("../services/automaticTaskCreator");

const enabled =
    String(process.env.AUTO_AI_ENABLED).toLowerCase() === "true";

const pollInterval = Number(
    process.env.AUTO_AI_POLL_INTERVAL_MS || 30000
);

async function startAutomaticTaskWorker() {
    if (!enabled) {
        console.log("Automatic AI task creation is disabled.");
        return;
    }

    console.log("Automatic AI Task Worker started.");

    while (true) {
        try {
            const count = await createAutomaticTasks();

            if (count > 0) {
                console.log(
                    `${count} automatic AI tasks created.`
                );
            }

        } catch (error) {
            console.error(
                "Automatic task worker error:",
                error.message
            );
        }

        await new Promise(resolve =>
            setTimeout(resolve, pollInterval)
        );
    }
}

module.exports = { startAutomaticTaskWorker };
