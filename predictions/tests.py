from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse

from .models import Prediction
from .views import machine_features, predict_row


class SingleMachinePredictionTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username='testuser',
            password='test-password',
        )
        self.client.login(username='testuser', password='test-password')

    def test_machine_features_match_model_encoding(self):
        values = [300, 310, 1550, 40, 100]

        self.assertEqual(
            machine_features('L', values),
            [300, 310, 1550, 40, 100, 1, 0],
        )
        self.assertEqual(
            machine_features('M', values),
            [300, 310, 1550, 40, 100, 0, 1],
        )
        self.assertEqual(
            machine_features('H', values),
            [300, 310, 1550, 40, 100, 0, 0],
        )

    def test_predict_row_returns_model_result_and_probability(self):
        result, probability = predict_row(
            'H', 300, 310, 1200, 60, 220
        )

        self.assertIn(result, (0, 1))
        self.assertGreaterEqual(probability, 0)
        self.assertLessEqual(probability, 1)

    def test_prediction_post_calls_model_and_saves_history(self):
        response = self.client.post(reverse('prediction'), {
            'machine_type': 'H',
            'prediction_horizon': '24h',
            'air_temperature': '300',
            'process_temperature': '310',
            'rotational_speed': '1200',
            'torque': '60',
            'tool_wear': '220',
        })

        self.assertEqual(response.status_code, 200)
        self.assertIn('prediction_details', response.context)
        prediction = Prediction.objects.get(user=self.user)
        self.assertEqual(prediction.machine_type, 'H')
        self.assertIn(prediction.result, (0, 1))
        self.assertGreaterEqual(prediction.probability, 0)
        self.assertLessEqual(prediction.probability, 100)
        self.assertEqual(prediction.prediction_horizon, '24h')

    def test_batch_prediction_redirects_then_displays_results(self):
        csv_file = SimpleUploadedFile(
            'machines.csv',
            (
                b'Type,Air temperature [K],Process temperature [K],'
                b'Rotational speed [rpm],Torque [Nm],Tool wear [min]\n'
                b'H,300,310,1200,60,220\n'
                b'L,300,310,1550,40,100\n'
            ),
            content_type='text/csv',
        )

        response = self.client.post(
            reverse('prediction'),
            {'csv_file': csv_file},
        )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.url, reverse('prediction'))
        result_response = self.client.get(reverse('prediction'))
        self.assertEqual(len(result_response.context['batch_results']), 2)
