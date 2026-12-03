# Project Description

## Title
E-Commerce Product Return Prediction System

## Problem statement
Product returns create reverse-logistics costs and operational challenges for online retailers. This project builds a binary classification model that estimates whether an order will be returned using order, product, browsing and historical customer features.

## Objective
Predict the `returned` target (1 = returned, 0 = not returned) using the labelled training dataset. The output is an estimate, not a guarantee.

## Dataset fields
The training file contains 200,000 rows and 16 columns. `order_id` is an identifier and `returned` is the target. The remaining 14 fields are model inputs:
- Numeric: customer_age, product_price, discount_percent, product_rating, past_purchase_count, past_return_rate, delivery_delay_days, session_length_minutes, num_product_views, used_coupon.
- Categorical: device_type, product_category, shipping_method, payment_method.

The supplied training data had no nulls at initial inspection. Some values are outside reasonable domain ranges (including negative price, negative view counts and values outside expected rate/rating ranges); the training workflow flags these and converts them to missing for pipeline imputation.

## Evaluation
Use accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix and error analysis. Choose the model based on validation data, then report final results on the untouched test split.

## Limitations and ethics
The dataset may not represent every retailer or customer group. Features can reflect historical patterns and should not be interpreted as causes. Avoid using the prediction to deny customer rights or penalize individuals. Monitor performance and fairness before any real deployment.
