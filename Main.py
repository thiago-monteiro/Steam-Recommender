import mimetypes
from flask import Flask, request, Response, render_template
import pandas as pd
import pickle
import random
import numpy as np
import json
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
game_features_df = pd.read_csv('Data/game_attributes.csv')
user_features_df = pd.read_csv('Data/user_attribute_features.csv').set_index('user_id')
steam_games_df = pd.read_csv('Data/steam_games.csv')
with open('Data/user_play_list.pkl','rb') as f:
    user_play_list = pickle.load(f)

def cosine_score(user1, user2):
  score = cosine_similarity(user1.values.reshape(1, -1), user2.values.reshape(1,-1))[0][0]
  return score

def recommend_games(user_id, n=10):
  '''
  Given a user id, recommend games to that user. By default 10 games are recommended
  '''

  # Get user features
  user = user_features_df.loc[user_id]
  # Get games played by the user
  play_list = user_play_list[user_id]
  other_users = user_features_df[user_features_df.index != user_id]

  scores = other_users.apply(lambda user2: cosine_score(user, user2), axis=1).sort_values(ascending=False)

  rec_idx = 0
  recommended_games = user_play_list[scores.index[rec_idx]]
  recommended_games = list(filter((lambda gid: gid not in play_list), recommended_games))

  while (len(recommended_games) < n):
    rec_idx += 1
    additional_games = user_play_list[scores.index[rec_idx]]
    recommended_games.extend(list(filter((lambda gid: gid not in play_list), additional_games)))
  
  return recommended_games[:n]

def return_recommended_games(user_id):
    new_titles = get_recommended_games(user_id)
    response_dict = {"recommended": new_titles}
    return Response(json.dumps(response_dict), mimetypes("application/json"))

def get_recommended_games(user_id):
    recommendations = recommend_games(user_id)
    print(recommendations)
    titles = []
    for game in recommendations:
        filtered_games = steam_games_df[steam_games_df.id == int(game)]
        if filtered_games.shape[0] > 0:
            titles.append(filtered_games.iloc[0]['app_name'])
    return titles

def get_recent_play_history(user_id):
    last_ten_games = user_play_list[user_id][-10:]
    titles = []
    for game in last_ten_games:
        filtered_games = steam_games_df[steam_games_df.id == int(game)]
        if filtered_games.shape[0] > 0:
            titles.append(filtered_games.iloc[0]['app_name'])
    return titles

def get_playable_titles(user_id):
    played_games = set(user_play_list[user_id])
    playable_titles = []
    for ix in range(steam_games_df.shape[0]):
        game_id = steam_games_df.iloc[ix]['id']
        game_name = steam_games_df.iloc[ix]['app_name']
        
        if game_id not in played_games and not np.isnan(steam_games_df.iloc[ix]['id']):
            playable_titles.append({"id":int(game_id), "name": game_name})
    return playable_titles

@app.route('/user/<string:user_id>')
def user_page(user_id):
    if user_id in user_features_df.index:
        new_titles = get_recommended_games(user_id)
        recent_history = get_recent_play_history(user_id)
        playable_titles = get_playable_titles(user_id)
        return render_template('user_page.html', username = user_id,
                                recommended_games = new_titles,
                                play_history = recent_history,
                                selectable_titles = playable_titles )
                                
        #return render_template('user_page.html', username = user_id,
        #                        recommended_games = new_titles,
        #                        play_history = recent_history,
        #                        selectable_titles = playable_titles )
    else:
        return Response(response="Not Found", status=404)

@app.route('/selectgame', methods=['POST'])
def select_game(): 
    gameid = float(request.form['game'])
    username = request.form['username']
    user = user_features_df.loc[username]
    user_attrib_array = user.values.reshape(1,-1)
    game_attributes = game_features_df[game_features_df['id'] == gameid]
    game_attrib_array = game_attributes.drop('id',axis=1).values
    user_attrib_array += game_attrib_array
    for i in range(25):
        user_features_df.loc[username, 'clust_'+str(i)] = user_attrib_array[0,i]
    user_play_list[username].append(gameid)
    updated_df = user_features_df.reset_index()
    updated_df = updated_df.rename(columns={'index':'user_id'})
    updated_df.to_csv('Data/user_gaming_attributes.csv', index=False)

    with open('Data/user_play_list.pkl','wb') as f:
        pickle.dump(user_play_list, f)
    return 'SELECTED!'


@app.route('/createuser', methods=['POST'])
def create_user():
    global user_features_df
    username = request.form['username']
    user_play_list[username] = []

    # Generate random numbers for each game attribute
    max_values = user_features_df.max()
    new_attributes = []
    for max_val in max_values:
        new_attributes.append(random.randint(0, max_val))
    row = pd.DataFrame([new_attributes], columns = user_features_df.columns, index=[username])
    user_features_df = user_features_df.append(row)
    updated_df = user_features_df.reset_index()
    updated_df = updated_df.rename(columns={'index':'user_id'})
    updated_df.to_csv('Data/user_gaming_attributes.csv', index=False)
    with open('Data/user_play_list.pkl','wb') as f:
        pickle.dump(user_play_list, f)
    return "CREATED!"

@app.route('/new-user')
def new_user():
    return render_template('new_users.html')

@app.route('/existing-user')
def existing_user():
    return render_template('current_users.html')

@app.route('/')
def hello_word():
    return '<a href="/new-user"><button>New User</button></a><br /><a href="/existing-user"><button>Existing User</button></a>'

if __name__ == '__main__':
    app.run(debug=True)