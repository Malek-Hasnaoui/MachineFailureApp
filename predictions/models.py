from django.conf import settings
from django.db import models


class Prediction(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        null=True,
        blank=True,
        related_name='predictions',
    )
    machine_type = models.CharField(max_length=1)
    air_temperature = models.FloatField()
    process_temperature = models.FloatField()
    rotational_speed = models.FloatField()
    torque = models.FloatField()
    tool_wear = models.FloatField()
    result = models.IntegerField()
    probability = models.FloatField()
    prediction_horizon = models.CharField(max_length=10, default='24h')
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{'Failure' if self.result == 1 else 'Normal'} ({self.created_at:%Y-%m-%d %H:%M})"
