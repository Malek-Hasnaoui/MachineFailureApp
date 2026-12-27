import csv
import io
import json
import joblib
import math
import smtplib
from pathlib import Path
from functools import lru_cache

from django.conf import settings
from django.db.models import Count
from django.db.models.functions import TruncDate
from django.db import transaction
from django.shortcuts import redirect, render
from django.contrib import messages
from django.core.mail import send_mail
from django.template.loader import render_to_string
from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import UserCreationForm

from .models import Prediction


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / 'ml_models'
MODEL_PATH = MODEL_DIR / 'random_forest_model.pkl'
TYPE_MAP = {'L': 0, 'M': 1, 'H': 2}
MODEL_FEATURES = [
    'Air temperature [K]',
    'Process temperature [K]',
    'Rotational speed [rpm]',
    'Torque [Nm]',
    'Tool wear [min]',
    'Type_L',
    'Type_M',
]


@lru_cache(maxsize=1)
def load_model():
    """Tchargi el modele w el scaler marra wahda w tkhallihom cached."""
    if not MODEL_PATH.exists():
        return None, None

    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or not {'model', 'scaler', 'feature_names'} <= bundle.keys():
        raise RuntimeError(
            'The model file must contain model, scaler, and feature_names.'
        )
    if list(bundle['feature_names']) != MODEL_FEATURES:
        raise RuntimeError(
            'The model feature columns do not match the application input format.'
        )
    model = bundle['model']
    scaler = bundle['scaler']
    return model, scaler


def predict_features(feature_rows):
    """Tscale el mesures w traja3 natijet el prediction w el probabilite."""
    model, scaler = load_model()
    if model is None:
        raise RuntimeError(
            'Model files are missing. Run: python predictions/train_models.py'
        )
    scaled_features = scaler.transform(feature_rows)
    predictions = model.predict(scaled_features)
    probabilities = model.predict_proba(scaled_features)
    class_indexes = {
        int(class_value): index
        for index, class_value in enumerate(model.classes_)
    }
    return [
        (int(result), float(probabilities[index][class_indexes[int(result)]]))
        for index, result in enumerate(predictions)
    ]


def machine_features(machine_type, values):
    """T7awwel type mta3 el machine lel format elli yest7a9ou el modele."""
    return [
        *values,
        int(machine_type == 'L'),
        int(machine_type == 'M'),
    ]


def predict_row(machine_type, air_temperature, process_temperature,
                rotational_speed, torque, tool_wear):
    """Tjamma3 mesures machine wa7da w ta3melha prediction."""
    values = [
        air_temperature, process_temperature, rotational_speed, torque, tool_wear
    ]
    return predict_features([machine_features(machine_type, values)])[0]


def send_failure_alert(message, html_message=None):
    """Tba3ath email alert ki el modele yetwa9a3 panne."""
    if not settings.MAIL_ALERT_TO:
        raise RuntimeError('Configure MAIL_ALERT_TO to receive failure alerts.')
    if not settings.EMAIL_HOST or not settings.DEFAULT_FROM_EMAIL:
        raise RuntimeError(
            'Configure EMAIL_HOST and DEFAULT_FROM_EMAIL to send failure alerts.'
        )

    sent_count = send_mail(
        'Machine failure prediction alert',
        message,
        settings.DEFAULT_FROM_EMAIL,
        [settings.MAIL_ALERT_TO],
        fail_silently=False,
        html_message=html_message,
    )
    if sent_count != 1:
        raise RuntimeError('The failure alert email was not accepted for delivery.')


@login_required
def dashboard(request):
    """Twarri statistiques w historique predictions mta3 el user."""
    predictions = Prediction.objects.filter(user=request.user)
    total = predictions.count()
    failures = predictions.filter(result=1).count()
    normal = total - failures
    failure_rate = round((failures / total * 100), 1) if total else 0

    trend = (
        predictions.annotate(date=TruncDate('created_at'))
        .values('date')
        .annotate(total=Count('id'))
        .order_by('date')[:30]
    )
    dates = [item['date'].isoformat() for item in trend]
    trend_counts = [item['total'] for item in trend]

    metrics_path = MODEL_DIR / 'metrics.json'
    metrics = {'accuracy': None, 'precision': None, 'recall': None, 'f1': None}
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())

    context = {
        'total': total,
        'failures': failures,
        'normal': normal,
        'failure_rate': failure_rate,
        'recent_predictions': predictions[:10],
        'dates': json.dumps(dates),
        'trend_counts': json.dumps(trend_counts),
        'metrics': metrics,
    }
    return render(request, 'predictions/dashboard.html', context)


@login_required
def prediction(request):
    """Tetsarref fi prediction wa7da wala tab3ath CSV lel traitement batch."""
    result = None
    probability = None
    prediction_details = None
    batch_results = request.session.pop('batch_results', None)
    if request.method == 'POST':
        if request.FILES.get('csv_file'):
            return batch_prediction(request)
        try:
            machine_type = request.POST['machine_type'].upper()
            if machine_type not in TYPE_MAP:
                raise ValueError('Invalid machine type')
            air_temperature = float(request.POST['air_temperature'])
            process_temperature = float(request.POST['process_temperature'])
            rotational_speed = float(request.POST['rotational_speed'])
            torque = float(request.POST['torque'])
            tool_wear = float(request.POST['tool_wear'])

            if min(air_temperature, process_temperature, rotational_speed,
                   torque, tool_wear) < 0:
                raise ValueError('All measurements must be positive.')

            result, probability = predict_row(
                machine_type, air_temperature, process_temperature,
                rotational_speed, torque, tool_wear
            )
            temperature_difference = process_temperature - air_temperature
            risk_factors = []
            if tool_wear > 190:
                risk_factors.append('tool wear above 190 min')
            if torque > 52:
                risk_factors.append('torque above 52 Nm')
            if rotational_speed < 1400:
                risk_factors.append('rotational speed below 1400 rpm')
            if temperature_difference > 12:
                risk_factors.append('process-air temperature difference above 12 K')
            if machine_type == 'H':
                risk_factors.append('machine type H')
            prediction_details = {
                'machine_type': machine_type,
                'risk_factors': risk_factors,
            }
            Prediction.objects.create(
                user=request.user,
                machine_type=machine_type,
                air_temperature=air_temperature,
                process_temperature=process_temperature,
                rotational_speed=rotational_speed,
                torque=torque,
                tool_wear=tool_wear,
                result=result,
                probability=round(probability * 100, 1),
            )
            messages.success(request, 'Prediction saved to history.')
            if result == 1:
                alert_message = (
                    'A machine failure was predicted.\n\n'
                    f'Machine type: {machine_type}\n'
                    f'Air temperature: {air_temperature} K\n'
                    f'Process temperature: {process_temperature} K\n'
                    f'Rotational speed: {rotational_speed} rpm\n'
                    f'Torque: {torque} Nm\n'
                    f'Tool wear: {tool_wear} min\n'
                    f'Model confidence: {probability * 100:.1f}%'
                )
                try:
                    send_failure_alert(alert_message)
                except (OSError, RuntimeError, smtplib.SMTPException, ValueError) as exc:
                    messages.error(
                        request,
                        f'Prediction saved, but the failure alert email could not be sent: {exc}',
                    )
        except (KeyError, ValueError, RuntimeError) as exc:
            messages.error(request, str(exc))

    return render(request, 'predictions/prediction.html', {
        'result': result,
        'probability': round(probability * 100, 1) if probability is not None else None,
        'prediction_details': prediction_details,
        'batch_results': batch_results,
    })


@login_required
def batch_prediction(request):
    """Tvalidate CSV, ta3mel prediction lel machines lkol w tsajjel el natayej."""
    csv_file = request.FILES['csv_file']
    if not csv_file.name.lower().endswith('.csv'):
        messages.error(request, 'Please upload a CSV file.')
        return redirect('prediction')

    try:
        text = csv_file.read().decode('utf-8-sig')
        reader = csv.DictReader(io.StringIO(text))
        required = {
            'Type', 'Air temperature [K]', 'Process temperature [K]',
            'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]',
        }
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                'CSV columns must include: Type, Air temperature [K], '
                'Process temperature [K], Rotational speed [rpm], '
                'Torque [Nm], and Tool wear [min].'
            )

        rows = []
        feature_rows = []
        for row_number, row in enumerate(reader, start=2):
            machine_type = (row['Type'] or '').strip().upper()
            if machine_type not in TYPE_MAP:
                raise ValueError(f'Row {row_number}: invalid machine Type.')
            try:
                values = [
                    float(row['Air temperature [K]']),
                    float(row['Process temperature [K]']),
                    float(row['Rotational speed [rpm]']),
                    float(row['Torque [Nm]']),
                    float(row['Tool wear [min]']),
                ]
            except (TypeError, ValueError) as exc:
                raise ValueError(f'Row {row_number}: measurements must be numbers.') from exc
            if not all(math.isfinite(value) and value >= 0 for value in values):
                raise ValueError(
                    f'Row {row_number}: measurements must be finite and non-negative.'
                )
            rows.append((row_number, machine_type, values))
            feature_rows.append(machine_features(machine_type, values))

        if not rows:
            raise ValueError('The CSV file contains no machine records.')

        batch_predictions = predict_features(feature_rows)

        batch_results = []
        history = []
        for (row_number, machine_type, values), (result, probability) in zip(
            rows, batch_predictions
        ):
            history.append(Prediction(
                user=request.user,
                machine_type=machine_type,
                air_temperature=values[0],
                process_temperature=values[1],
                rotational_speed=values[2],
                torque=values[3],
                tool_wear=values[4],
                result=result,
                probability=round(probability * 100, 1),
            ))
            batch_results.append({
                'row': row_number,
                'machine_type': machine_type,
                'result': result,
                'label': 'Failure' if result else 'Normal',
                'probability': round(probability * 100, 1),
            })

        with transaction.atomic():
            Prediction.objects.bulk_create(history, batch_size=1000)
        messages.success(request, f'{len(batch_results)} rows processed.')
        failures = [row for row in batch_results if row['result'] == 1]
        if failures:
            alert_lines = ['Machine failures were predicted in the uploaded CSV:']
            alert_lines.extend(
                f"Row {row['row']}: Type {row['machine_type']}, "
                f"confidence {row['probability']:.1f}%"
                for row in failures
            )
            html_message = render_to_string(
                'predictions/emails/batch_failure_alert.html',
                {'failures': failures},
            )
            try:
                send_failure_alert('\n'.join(alert_lines), html_message)
            except (OSError, RuntimeError, smtplib.SMTPException, ValueError) as exc:
                messages.error(
                    request,
                    f'CSV predictions saved, but the failure alert email could not be sent: {exc}',
                )
        request.session['batch_results'] = batch_results
        return redirect('prediction')
    except (UnicodeDecodeError, csv.Error, KeyError, ValueError,
            RuntimeError) as exc:
        messages.error(request, str(exc))
        return redirect('prediction')


def register(request):
    """T5alli el user ya3mel compte w tconnectih ba3d ma yetsajjel."""
    if request.user.is_authenticated:
        return redirect('dashboard')
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            messages.success(request, 'Account created successfully.')
            return redirect('dashboard')
    else:
        form = UserCreationForm()
    return render(request, 'registration/register.html', {'form': form})
