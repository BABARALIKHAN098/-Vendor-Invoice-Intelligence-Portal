import joblib 
import pandas as pd
MODEL_PATH='models/predict_freight_model.pkl'

def load_model(model_path:str=MODEL_PATH):
    """ load the training model of the predicting the freight cost """
    with open(model_path,'rb') as f:
        model=joblib.load(f)
        return model
def predict_freight_cost(input_data):
    
    """ predict Freight cost for new vendor invoice.
    parameter 
    ______________
    
    input_data:dict
    returns
    ____________________
    
    pd.DataFrame with predicted freight cost
    """

    model=load_model()
    input_df=pd.DataFrame(input_data)
    input_df['predicted_Freight']=model.predict(input_df).round()
    return input_df
if __name__== "__main__":
    #Example as input to predict freight cost for the vendor
    sample_data={
        'Dollars':[4000,5000,6000,4050]
    }
    prediction=predict_freight_cost(sample_data)
    print(prediction)
    
  
    