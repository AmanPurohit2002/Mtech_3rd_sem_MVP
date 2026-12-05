"""
Smoke and invariant tests for the Financial Wellness Agent pipeline.
Run: python -m unittest discover -s tests -v
"""

import json
import os
import unittest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
FIG_DIR = os.path.join(BASE_DIR, 'figures')


class TestPipelineArtifacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(MODEL_DIR, 'all_metrics.json'), 'r') as f:
            cls.metrics = json.load(f)

    def test_required_model_files_exist(self):
        required = [
            'all_metrics.json',
            'lstm_best.pth',
            'ppo_savings_agent.zip',
            'xgb_overdraft_classifier.pkl',
            'rf_penalty_classifier.pkl',
            'scaler_classifier.pkl',
            'scaler_lstm_features.pkl',
            'scaler_lstm_target.pkl',
            'shap_values.npy',
        ]
        for fname in required:
            path = os.path.join(MODEL_DIR, fname)
            self.assertTrue(os.path.exists(path), f"Missing model artifact: {fname}")
            self.assertGreater(os.path.getsize(path), 0, f"Empty model artifact: {fname}")

    def test_all_twelve_figures_exist(self):
        expected = [
            'fig1_dataset_overview.png',
            'fig2_confusion_matrix.png',
            'fig3_roc_curve.png',
            'fig4_precision_recall.png',
            'fig5_feature_importance.png',
            'fig6_cashflow_forecast.png',
            'fig7_model_comparison.png',
            'fig8_classifier_comparison.png',
            'fig9_agent_effectiveness.png',
            'fig10_balance_patterns.png',
            'fig11_training_loss.png',
            'fig12_system_architecture.png',
        ]
        for fname in expected:
            path = os.path.join(FIG_DIR, fname)
            self.assertTrue(os.path.exists(path), f"Missing figure: {fname}")
            self.assertGreater(os.path.getsize(path), 10_000, f"Figure looks empty: {fname}")

    def test_metrics_schema_and_real_baselines(self):
        self.assertEqual(self.metrics['run_config']['seed'], 42)
        self.assertGreater(self.metrics['run_config']['lstm_split']['val'], 0)
        self.assertIn('random_forest', self.metrics['classifier'])
        self.assertIn('logistic_regression', self.metrics['classifier'])
        self.assertIn('xgboost_without_balance_features', self.metrics['classifier'])
        self.assertGreater(len(self.metrics['lstm_history']['val_loss']), 0)

    def test_guardrail_zero_agent_induced_overdrafts(self):
        rl = self.metrics['rl_agent']
        self.assertEqual(rl['rl_with_guardrail']['overdrafts'], 0)
        self.assertEqual(rl['qlearning_with_guardrail']['overdrafts'], 0)

    def test_lstm_outperforms_baselines(self):
        self.assertLess(self.metrics['lstm_forecaster']['mae'], self.metrics['arima_baseline']['mae'])
        self.assertLess(self.metrics['lstm_forecaster']['mae'], self.metrics['sma_baseline']['mae'])


class TestFastAPIInference(unittest.TestCase):
    def test_assess_customer_live_pipeline(self):
        import app
        res = app.assess_financial_health('CUST_0001')
        self.assertEqual(res['customer_id'], 'CUST_0001')
        self.assertEqual(len(res['lstm_forecast_7d']), 7)
        self.assertIn(res['guardrail_status'], ('PASSED', 'VETOED'))
        self.assertGreater(len(res['shap_top_features']), 0)
        if res['guardrail_status'] == 'VETOED':
            self.assertEqual(res['final_transfer'], 0.0)


if __name__ == '__main__':
    unittest.main()
