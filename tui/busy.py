from rich.progress import Progress


class BusyError(Exception):
	pass


class Busy:
	def __init__(self, description: str, total: float = 100):
		self.progress = Progress()
		self.task = self.progress.add_task(description, total=total)

	def start(self):
		if self.progress.live.is_started:
			raise BusyError("Progress is already running")
		self.progress.start()

	def update(self, value: float = 1.0):
		if not self.progress.live.is_started:
			raise BusyError("Progress is not running")
		self.progress.update(self.task, completed=value)

	def stop(self):
		if not self.progress.live.is_started:
			raise BusyError("Progress is not running")
		self.progress.stop()
