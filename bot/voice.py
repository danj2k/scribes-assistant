"""Voice state management for Scribe's Assistant.

Handles auto-disconnect when the bot is left alone in a voice channel,
implementing the idle timeout feature, and stale-key recovery when DAVE
encryption keys become invalid after a voice reconnect.
"""

import asyncio
import logging
import time
from datetime import datetime, timezone

import discord
from discord.ext import commands

from shared.database import STATUS_RECORDING


# Track idle check tasks per guild
_idle_tasks: dict[int, asyncio.Task] = {}

logger = logging.getLogger("scribes.voice")


async def on_voice_state_update(
    bot: commands.Bot,
    member: discord.Member,
    before: discord.VoiceState,
    after: discord.VoiceState,
):
    """Handle voice state changes.
    
    When the bot is left alone in a voice channel, start an idle timer.
    When a user joins, cancel the timer. When the timer expires, end the
    session and disconnect.
    """
    # Ignore bot's own voice state changes
    if member.bot:
        return
    
    guild = member.guild
    if not guild.voice_client:
        return
    
    # Check if the bot is in a voice channel in this guild
    bot_vc = guild.voice_client
    if not bot_vc or not bot_vc.channel:
        return
    
    # Count non-bot members in the bot's channel
    members_in_channel = [
        m for m in bot_vc.channel.members if not m.bot
    ]
    
    if len(members_in_channel) == 0:
        # Bot is alone — start idle timer
        bot.logger.info(
            f"Bot alone in {bot_vc.channel.name}, starting idle timer "
            f"({bot.config.idle_timeout}s)"
        )
        _idle_tasks[guild.id] = asyncio.create_task(
            _idle_timeout(bot, guild, bot_vc)
        )
    else:
        # User joined — cancel idle timer if running
        if guild.id in _idle_tasks:
            _idle_tasks[guild.id].cancel()
            del _idle_tasks[guild.id]
            bot.logger.info("User joined, cancelling idle timer")


async def _idle_timeout(bot, guild, voice_client):
    try:
        await asyncio.sleep(bot.config.idle_timeout)

        # Session is still active — end it
        db = bot.db
        guild_id = str(guild.id)
        active = db.get_active_session(guild_id)

        if active:
            session_id = active["id"]

            # Stop recording — triggers the recording callback
            if voice_client.is_recording():
                voice_client.stop_recording()

            # Await the recording future so WAV files finish writing
            # before we disconnect and end the session.  Mirrors the
            # same pattern used in /stop (commands.py) to avoid the
            # race between the recording callback writing files and
            # end_session() queuing the session for transcription.
            recording_future = getattr(bot, "_recording_futures", {}).pop(guild.id, None)
            audio_count = None
            if recording_future is not None:
                try:
                    audio_count = await asyncio.wait_for(
                        asyncio.shield(recording_future), timeout=30.0
                    )
                except asyncio.TimeoutError:
                    bot.logger.warning(
                        f"Session {session_id}: recording callback timed out "
                        f"after 30s during idle timeout, proceeding with "
                        "whatever files were registered"
                    )
                except Exception as e:
                    bot.logger.error(
                        f"Session {session_id}: recording callback failed "
                        f"during idle timeout: {e}"
                    )

            # Disconnect
            if voice_client.is_connected():
                await voice_client.disconnect()

            # If the callback detected zero audio files (nobody spoke),
            # mark as failed so the session doesn't block future recordings.
            if not audio_count:
                if audio_count is None:
                    # No recording future existed — the callback either already
                    # completed synchronously or recording was never in-flight.
                    # End the session normally.
                    db.end_session(session_id)
                else:
                    # Zero audio files; callback already called fail_session()
                    pass

                bot.logger.info(
                    f"Session {session_id}: idle timeout with no audio "
                    f"(count={audio_count}), marked as failed"
                )
            else:
                # Mark as queued for transcription
                db.end_session(session_id)
                bot.logger.info(
                    f"Session {session_id} auto-ended after idle timeout"
                )

            # Notify the channel
            channel = guild.get_channel(int(active["discord_channel_id"]))
            if channel:
                msg = (
                    f"Session `{session_id}` ended automatically "
                    f"(bot was idle for {bot.config.idle_timeout}s)."
                )
                if not audio_count:
                    msg += " Nobody spoke — no transcript will be generated."
                else:
                    msg += " Queued for transcription."
                await channel.send(msg)
        else:
            # No active session, just disconnect
            if voice_client.is_connected():
                await voice_client.disconnect()

    except asyncio.CancelledError:
        pass
    finally:
        _idle_tasks.pop(guild.id, None)


async def recover_from_stale_keys(bot: commands.Bot) -> None:
    """Recover from stale DAVE keys by disconnecting and reconnecting.
    
    When DAVE/MLS keys become stale after a voice reconnect, audio packets
    cannot be decrypted.  This handler:
    1. Stops recording (preserving audio captured so far)
    2. Disconnects from the voice channel
    3. Reconnects to the same channel
    4. Waits for a fresh DAVE handshake
    5. Restarts recording
    
    The session continues — audio captured before the stale keys is preserved,
    and recording resumes after the reconnect.  There will be a gap in the
    audio (typically 2-5 seconds) during the reconnect.
    """
    guild_id = None
    session_id = None
    voice_channel = None
    
    try:
        # Find the active session
        active = bot.db.get_any_active_session()
        if not active:
            logger.warning("Stale-key recovery: no active session found")
            return
        
        session_id = active["id"]
        guild_id = int(active["discord_guild_id"])
        guild = bot.get_guild(guild_id)
        
        if not guild or not guild.voice_client:
            logger.warning(f"Stale-key recovery: no voice client for guild {guild_id}")
            return
        
        voice_client = guild.voice_client
        if not voice_client.is_connected():
            logger.warning(f"Stale-key recovery: voice client not connected")
            return
        
        voice_channel = voice_client.channel
        logger.info(
            f"Session {session_id}: stale keys detected, initiating recovery "
            f"(channel: {voice_channel.name})"
        )
        
        # Notify the channel that we're recovering
        channel_id = int(active["discord_channel_id"])
        channel = bot.get_channel(channel_id)
        if channel:
            await channel.send(
                f"⚠️ Voice encryption issue detected in session `{session_id}`. "
                f"Reconnecting to refresh encryption keys... (recording will resume in a few seconds)"
            )
        
        # Stop recording — this triggers the recording callback which writes
        # audio files to disk.  We need to wait for it to finish before
        # disconnecting.
        if voice_client.is_recording():
            voice_client.stop_recording()
        
        # Wait for the recording callback to finish
        recording_future = getattr(bot, "_recording_futures", {}).pop(guild_id, None)
        if recording_future is not None:
            try:
                audio_count = await asyncio.wait_for(
                    asyncio.shield(recording_future), timeout=30.0
                )
                logger.info(
                    f"Session {session_id}: recording callback completed "
                    f"({audio_count} files saved)"
                )
            except asyncio.TimeoutError:
                logger.warning(
                    f"Session {session_id}: recording callback timed out after 30s"
                )
            except Exception as e:
                logger.error(
                    f"Session {session_id}: recording callback failed: {e}"
                )
        
        # Disconnect from voice
        logger.info(f"Session {session_id}: disconnecting from voice channel")
        await voice_client.disconnect()
        await asyncio.sleep(1)  # Brief pause before reconnect
        
        # Reconnect to the same voice channel
        logger.info(f"Session {session_id}: reconnecting to {voice_channel.name}")
        new_vc = await voice_channel.connect()
        
        # Wait for DAVE handshake (same logic as /start)
        DAVE_WAIT_TIMEOUT = 15
        DAVE_POLL_INTERVAL = 0.25
        
        dave_session = new_vc._connection.dave_session
        if dave_session is not None:
            logger.info(
                f"Session {session_id}: waiting for DAVE handshake..."
            )
            elapsed = 0.0
            while not dave_session.ready:
                if elapsed >= DAVE_WAIT_TIMEOUT:
                    logger.error(
                        f"Session {session_id}: DAVE handshake failed after "
                        f"{DAVE_WAIT_TIMEOUT}s — recovery aborted"
                    )
                    if channel:
                        await channel.send(
                            f"❌ Voice reconnection failed for session `{session_id}`. "
                            f"DAVE handshake did not complete. "
                            f"Use `/stop` to end the session, then `/start` to try again."
                        )
                    await new_vc.disconnect(force=True)
                    return
                await asyncio.sleep(DAVE_POLL_INTERVAL)
                elapsed += DAVE_POLL_INTERVAL
            
            logger.info(
                f"Session {session_id}: DAVE handshake completed after {elapsed:.1f}s"
            )
        
        # Restart recording with a new sink
        from bot.commands import make_recording_after_callback
        from bot.timestamped_sink import TimestampedWaveSink
        
        recording_start = time.monotonic()
        sink = TimestampedWaveSink(recording_start=recording_start)
        after_cb, recording_done = make_recording_after_callback(
            bot, session_id, str(guild_id), str(channel_id), sink
        )
        new_vc.start_recording(sink, after_cb, None)
        
        # Store the new recording future
        if not hasattr(bot, "_recording_futures"):
            bot._recording_futures = {}
        bot._recording_futures[guild_id] = recording_done
        
        logger.info(f"Session {session_id}: recording resumed after recovery")
        
        if channel:
            await channel.send(
                f"✅ Voice reconnection successful. Recording resumed for session `{session_id}`."
            )
    
    except Exception as e:
        logger.error(f"Stale-key recovery failed: {e}", exc_info=True)
        
        # Notify the channel
        if session_id:
            active = bot.db.get_any_active_session()
            if active:
                channel_id = int(active["discord_channel_id"])
                channel = bot.get_channel(channel_id)
                if channel:
                    await channel.send(
                        f"❌ Voice reconnection failed for session `{session_id}`: {e}. "
                        f"Use `/stop` to end the session, then `/start` to try again."
                    )