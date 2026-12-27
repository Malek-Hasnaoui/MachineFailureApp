
from unittest.mock import patch

from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse

from .models import Prediction
from .views import machine_features, predict_row


class SingleMachinePredictionTests(TestCase):

    # Houni n7adhrou l'environnement mta3 les tests :
    # na3mlou User tajribi w na3mloulou Login
    # bech najmou na3mlou bih les tests.

    def setUp(self):
        self.user = User.objects.create_user(
            username='testuser',
            password='test-password',
        )
        self.client.login(username='testuser', password='test-password')


    # Houni net2akdou elli les données mta3 machine
    # yet7awlou nafs tari9et l'encodage elli sta3malneha
    # waqt training mta3 model (One-Hot Encoding).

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


    # Houni njarbou fonction predict_row :
    # net2akdou elli model yrajja3 resultat 0 wala 1
    # w probability tkoun bin 0 w 1.

    def test_predict_row_returns_model_result_and_probability(self):
        result, probability = predict_row(
            'H', 300, 310, 1200, 60, 220
        )

        self.assertIn(result, (0, 1))
        self.assertGreaterEqual(probability, 0)
        self.assertLessEqual(probability, 1)


    # Houni njarbou prediction mta3 machine wa7da :
    # nab3thou les données lel Django b POST,
    # net2akdou elli prediction t5dem w tet3aredh fel page,
    # w zeda tet5azen fel base de données.

    def test_prediction_post_calls_model_and_saves_history(self):
        response = self.client.post(reverse('prediction'), {
            'machine_type': 'H',
            'air_temperature': '300',
            'process_temperature': '310',
            'rotational_speed': '1200',
            'torque': '60',
            'tool_wear': '220',
        })

        self.assertEqual(response.status_code, 200)
        self.assertIn('prediction_details', response.context)
        self.assertNotContains(response, 'name="prediction_horizon"')

        prediction = Prediction.objects.get(user=self.user)

        self.assertEqual(prediction.machine_type, 'H')
        self.assertIn(prediction.result, (0, 1))
        self.assertGreaterEqual(prediction.probability, 0)
        self.assertLessEqual(prediction.probability, 100)
        self.assertEqual(prediction.prediction_horizon, '24h')

    def test_failure_prediction_sends_email_alert(self):
        with self.settings(
            EMAIL_BACKEND='django.core.mail.backends.locmem.EmailBackend',
            EMAIL_HOST='smtp.example.com',
            DEFAULT_FROM_EMAIL='alerts@example.com',
            MAIL_ALERT_TO='recipient@example.com',
        ):
            with patch(
                'predictions.views.predict_row', return_value=(1, 0.85)
            ), patch('predictions.views.send_mail', return_value=1) as send_mail_mock:
                response = self.client.post(reverse('prediction'), {
                    'machine_type': 'H',
                    'air_temperature': '300',
                    'process_temperature': '310',
                    'rotational_speed': '1200',
                    'torque': '60',
                    'tool_wear': '220',
                })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(send_mail_mock.call_args.args[3], ['recipient@example.com'])
        self.assertIn('failure was predicted', send_mail_mock.call_args.args[1])

    def test_normal_prediction_does_not_send_email_alert(self):
        with patch(
            'predictions.views.predict_row', return_value=(0, 0.9)
        ), patch('predictions.views.send_failure_alert') as send_alert_mock:
            self.client.post(reverse('prediction'), {
                'machine_type': 'L',
                'air_temperature': '300',
                'process_temperature': '310',
                'rotational_speed': '1550',
                'torque': '40',
                'tool_wear': '100',
            })

        send_alert_mock.assert_not_called()

    # Houni njarbou prediction mta3 barcha machines
    # marra wa7da b fichier CSV :
    # na3mlou fichier tajribi, nab3thouh lel Django,
    # net2akdou elli ya3mel Redirect,
    # ba3d net2akdou elli les résultats yet3ardhou
    # w les prédictions yet5aznou fel base de données.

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
        self.assertEqual(
            Prediction.objects.filter(user=self.user).count(),
            2,
        )

    def test_batch_failure_sends_one_email_with_failed_rows(self):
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
        with self.settings(
            EMAIL_BACKEND='django.core.mail.backends.locmem.EmailBackend',
            EMAIL_HOST='smtp.example.com',
            DEFAULT_FROM_EMAIL='alerts@example.com',
            MAIL_ALERT_TO='recipient@example.com',
        ):
            with patch(
                'predictions.views.predict_features',
                return_value=[(1, 0.85), (0, 0.9)],
            ), patch('predictions.views.send_mail', return_value=1) as send_mail_mock:
                response = self.client.post(
                    reverse('prediction'),
                    {'csv_file': csv_file},
                )

        self.assertEqual(response.status_code, 302)
        send_mail_mock.assert_called_once()
        self.assertIn('Row 2: Type H', send_mail_mock.call_args.args[1])
        html_message = send_mail_mock.call_args.kwargs['html_message']
        self.assertIn('CSV row', html_message)
        self.assertIn('>H</td>', html_message)
        self.assertIn('85.0%', html_message)
