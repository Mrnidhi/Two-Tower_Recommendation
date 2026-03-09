"""Kafka consumer for real-time feature updates."""

import asyncio
import json
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from aiokafka import AIOKafkaConsumer
from kafka import KafkaConsumer
from loguru import logger


class KafkaFeatureConsumer:
    """Consumes events from Kafka for real-time feature processing."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.bootstrap_servers = config.get("bootstrap_servers", "localhost:9092")
        self.topics = config.get("topics", {})
        self.consumer_group = config.get("consumer_group", "recsys-consumer")
        self.auto_offset_reset = config.get("auto_offset_reset", "latest")
        self.consumer = None
        self.async_consumer = None
        self.handlers: Dict[str, Callable] = {}
        self.running = False
        self.messages_processed = 0
        self.messages_failed = 0
        self.last_message_time = None

    def register_handler(self, event_type: str, handler: Callable):
        self.handlers[event_type] = handler

    def start(self):
        logger.info("Starting Kafka consumer...")
        self.consumer = KafkaConsumer(
            *self.topics.values(),
            bootstrap_servers=self.bootstrap_servers,
            group_id=self.consumer_group,
            auto_offset_reset=self.auto_offset_reset,
            value_deserializer=lambda m: json.loads(m.decode("utf-8")),
            enable_auto_commit=True,
            auto_commit_interval_ms=5000,
        )
        self.running = True
        self._consume_loop()

    def _consume_loop(self):
        while self.running:
            try:
                messages = self.consumer.poll(timeout_ms=1000)
                for _, records in messages.items():
                    for record in records:
                        self._process_message(record)
            except Exception as e:
                logger.error(f"Error in consumer loop: {e}")
                self.messages_failed += 1

    def _process_message(self, record):
        try:
            event = record.value
            event_type = event.get("event_type", "unknown")
            if event_type in self.handlers:
                self.handlers[event_type](event)
            else:
                logger.warning(f"No handler for event type: {event_type}")
            self.messages_processed += 1
            self.last_message_time = datetime.now()
        except Exception as e:
            logger.error(f"Error processing message: {e}")
            self.messages_failed += 1

    async def start_async(self):
        logger.info("Starting async Kafka consumer...")
        self.async_consumer = AIOKafkaConsumer(
            *self.topics.values(),
            bootstrap_servers=self.bootstrap_servers,
            group_id=self.consumer_group,
            auto_offset_reset=self.auto_offset_reset,
            value_deserializer=lambda m: json.loads(m.decode("utf-8")),
        )
        await self.async_consumer.start()
        self.running = True
        try:
            async for msg in self.async_consumer:
                try:
                    event = msg.value
                    event_type = event.get("event_type", "unknown")
                    if event_type in self.handlers:
                        handler = self.handlers[event_type]
                        if asyncio.iscoroutinefunction(handler):
                            await handler(event)
                        else:
                            handler(event)
                    self.messages_processed += 1
                    self.last_message_time = datetime.now()
                except Exception as e:
                    logger.error(f"Error processing async message: {e}")
                    self.messages_failed += 1
        finally:
            await self.async_consumer.stop()

    def stop(self):
        logger.info("Stopping Kafka consumer...")
        self.running = False
        if self.consumer:
            self.consumer.close()

    def get_metrics(self) -> Dict[str, Any]:
        return {
            "messages_processed": self.messages_processed,
            "messages_failed": self.messages_failed,
            "success_rate": self.messages_processed / max(self.messages_processed + self.messages_failed, 1),
            "last_message_time": self.last_message_time.isoformat() if self.last_message_time else None,
            "running": self.running,
        }


class EventHandlers:
    """Event handlers for different Kafka event types."""

    def __init__(self, feature_store, retrieval_engine):
        self.feature_store = feature_store
        self.retrieval_engine = retrieval_engine

    def handle_user_click(self, event: Dict[str, Any]):
        user_id = event.get("user_id")
        item_id = event.get("item_id")
        timestamp = event.get("timestamp")
        self._update_streaming_features(user_id, "click", item_id, timestamp)

    def handle_user_view(self, event: Dict[str, Any]):
        user_id = event.get("user_id")
        item_id = event.get("item_id")
        timestamp = event.get("timestamp")
        duration = event.get("duration", 0)
        self._update_streaming_features(user_id, "view", item_id, timestamp, duration)

    def handle_item_update(self, event: Dict[str, Any]):
        item_id = event.get("item_id")
        updates = event.get("updates", {})
        if "embedding" in updates:
            import numpy as np
            try:
                self.retrieval_engine.update_index(
                    np.array([updates["embedding"]]), [item_id]
                )
            except Exception as e:
                logger.error(f"Failed to update item embedding: {e}")

    def _update_streaming_features(
        self, user_id: str, event_type: str, item_id: str,
        timestamp: str, duration: Optional[float] = None,
    ):
        import pandas as pd
        feature_data = pd.DataFrame([{
            "user_id": user_id,
            "event_timestamp": pd.to_datetime(timestamp),
            "clicks_5min": 1 if event_type == "click" else 0,
            "views_5min": 1,
            "avg_dwell_time_5min": duration or 0,
        }])
        try:
            self.feature_store.push_streaming_features(feature_data, "realtime_user_features")
        except Exception as e:
            logger.error(f"Failed to update streaming features: {e}")
