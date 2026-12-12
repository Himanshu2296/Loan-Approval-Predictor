<p align="center">
  <img src="./Loan Approval Predictor.png"
       alt="Loan Approval Predictor"
       width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/Machine_Learning-00B4D8?style=for-the-badge">
  <img src="https://img.shields.io/badge/Classification-8B5CF6?style=for-the-badge">
</p>

# Loan Approval Predictor

**Python · Machine learning · Binary classification**

This educational project explores a question about historical lending decisions. Given the information available when an application was submitted, can a classifier predict whether the lender recorded an approval or a rejection?

A prediction of past approval behavior says nothing directly about whether a borrower would repay a loan. The two questions require different target labels.

[Explore the source](https://github.com/Himanshu2296/Loan-Approval-Predictor) · [Evaluation guide](#evaluation-guide) · [Limitations](#limitations)

## Get a local copy

With Git and Python 3 installed, open PowerShell on Windows and run the following commands.

```powershell
git clone https://github.com/Himanshu2296/Loan-Approval-Predictor.git
Set-Location Loan-Approval-Predictor
py -m venv .venv
if (Test-Path .\requirements.txt) {
    .\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
}
```

These commands create an isolated environment and install listed dependencies if the repository includes a requirements file.

## Evaluation guide

Start with a baseline that always predicts the most common training label. Evaluate it and the trained model on the same held-out applications. If most applications were approved, even a model that always predicts approval could appear accurate.

Treating **approved** as the positive class gives the following interpretation.

| Recorded outcome | Predicted approval | Predicted rejection |
| --- | --- | --- |
| Approved | True positive | False negative |
| Rejected | False positive | True negative |

- **Precision** measures how often predicted approvals match recorded approvals.
- **Recall** measures what fraction of recorded approvals the classifier identifies.
- **Balanced accuracy** gives equal weight to the approval and rejection classes.

### Example of a misleading score

Suppose 80 of 100 applications were approved. A classifier that predicts approval every time gets 80% accuracy but identifies zero of the 20 rejections. Its balanced accuracy is 50%. This hypothetical example illustrates why both classes matter.

## Reproducibility checks

- Document the dataset source, label encoding and class counts.
- Exclude fields created after the lending decision, such as a final approval date.
- Split the data before fitting imputers, encoders or scalers.
- Keep repeated applications from the same borrower in a single split when evaluating performance on new borrowers.
- Record the split strategy, random seed, package versions and test-set confusion matrix.

## Limitations

Historical approvals may reflect past lending policies and biases. A model can reproduce those patterns even when its overall score is high. This project is intended for learning and should not be used to make real credit decisions. Keep personal financial records out of public examples and commits.

## Author

[Himanshu Jaiswal](https://github.com/Himanshu2296) · [LinkedIn](https://www.linkedin.com/in/himanshujaiswal220905/)
