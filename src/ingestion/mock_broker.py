from queue import Queue


class MockBroker:
    """
    Simple in-memory message broker.
    Simulates Kafka/RabbitMQ for the course project.
    """

    def __init__(self):
        self.queue = Queue()

    def publish(self, message):
        self.queue.put(message)

    def consume(self):
        if not self.queue.empty():
            return self.queue.get()
        return None

    def size(self):
        return self.queue.qsize()