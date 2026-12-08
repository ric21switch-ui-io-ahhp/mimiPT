            self.user,
            len(self.guilds),
            discord.utils.oauth_url(
                self.application_id,
                permissions=permissions,
                scopes=("bot", "applications.commands"),
            ),
        )

    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot:
            return
        if message.guild is not None and all(
            user.id != self.user.id for user in message.mentions
        ):
            return
        text = message.content.replace(f"<@{self.user.id}>", "").replace(
            f"<@!{self.user.id}>", ""
        ).strip()
        try:
            if not allowed(message.author, message.guild):
                await message.reply(not_allowed(message.author))
            elif not text:
                await message.reply("Write something after the mention, or try /hello.")
            else:
                async with message.channel.typing():
                    answer = await answer_for(
                        message.channel.id,
                        message.author.id,
                        text,
                    )
                for part in chunks(answer):
                    await message.reply(part)
        except discord.Forbidden:
            log.warning(
                "No permission to answer in #%s (%s). Give the bot Send Messages there.",
                message.channel,
                message.guild,
            )


def idle(reason: str) -> None:
    log.error(
        "%s Set DISCORD_TOKEN (Developer Portal > your app > Bot > Reset Token) in the Variables tab; "
        "Railway redeploys.",
        reason,
    )
    while True:
        time.sleep(3600)


def stop(*_: object) -> None:
    raise KeyboardInterrupt


def main() -> None:
    signal.signal(signal.SIGTERM, stop)
    if BAD_IDS:
        log.error(
            "ALLOWED_IDS takes numeric IDs; ignoring %s. Run /id for yours.%s",
            ", ".join(BAD_IDS),
            " Nobody can chat until it holds one." if LOCKED else "",
        )
    if not TOKEN:
        idle("DISCORD_TOKEN is empty.")

    try:
        init_db()
    except (OSError, sqlite3.Error) as error:
        log.exception("Could not initialize the persistent memory database: %s", error)
        idle("Memory database initialization failed. Check the Railway volume mount at /data.")

    log.info(
        "Starting (%s, %s)",
        f"AI: {AI_MODEL}" if AI_KEY else "echo mode",
        "locked" if LOCKED else f"{len(ALLOWED)} allowed IDs" if ALLOWED else "open to everyone",
    )
    delay = 5
    while True:
        try:
            Bot().run(TOKEN, log_handler=None)
            return
        except discord.LoginFailure:
            idle("Discord rejected DISCORD_TOKEN.")
        except discord.PrivilegedIntentsRequired:
            idle(
                "The code asks for a privileged intent that is off in the Developer Portal "
                "(Bot > Privileged Gateway Intents). Turn it on there, or remove it from the code."
            )
        except (aiohttp.ClientError, discord.DiscordException, OSError, asyncio.TimeoutError) as error:
            log.warning(
                "Can't reach Discord (%s); retrying in %d s.",
                error or type(error).__name__,
                delay,
            )
            time.sleep(delay)
            delay = min(delay * 2, 300)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
